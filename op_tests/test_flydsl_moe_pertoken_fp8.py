# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL MoE stage 2 for QuantType.per_Token fp8 (the `_pt` afp8_wfp8 kernels)."""

import pytest
import torch

import aiter
from aiter import dtypes
from aiter.fused_moe import moe_sorting
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.moe_kernels import (
    flydsl_moe_stage1,
    flydsl_moe_stage2,
    get_flydsl_kernel_params,
)
from aiter.ops.shuffle import shuffle_weight

_GFX950 = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx_runtime() != "gfx950",
    reason="the per_Token fp8 stage 2 is tuned and tested on gfx950",
)


def test_pt_name_selects_per_token_scales():
    base = "flydsl_moe2_afp8_wfp8_bf16_t32x128x256_atomic"
    assert "per_token" not in get_flydsl_kernel_params(base)
    params = get_flydsl_kernel_params(base + "_pt")
    assert params["per_token"] is True
    assert (params["tile_m"], params["tile_n"], params["tile_k"]) == (32, 128, 256)
    assert params["mode"] == "atomic"
    # A different sort block keeps its suffix in front of `_pt`.
    sbm = get_flydsl_kernel_params(
        "flydsl_moe2_afp8_wfp8_bf16_t32x128x128_reduce_bnt2_persist_sbm64_pt"
    )
    assert sbm["per_token"] is True and sbm["sort_block_m"] == 64
    assert sbm["mode"] == "reduce" and sbm["persist"] is True


@pytest.mark.parametrize(
    "name",
    [
        "flydsl_moe2_afp4_wfp4_bf16_t32x128x256_atomic_pt",  # fp4 x fp4
        "flydsl_moe2_afp8_wfp4_bf16_t32x128x256_atomic_pt",  # fp8 x fp4
        "flydsl_moe1_afp8_wfp4_bf16_t32x64x256_pt",  # an fp8 x fp4 stage 1
    ],
)
def test_pt_name_only_on_fp8_stage2(name):
    assert get_flydsl_kernel_params(name) is None


def test_pt_name_on_separated_stage1():
    params = get_flydsl_kernel_params("flydsl_moe1_afp8_wfp8_bf16_t32x64x256_pt")
    assert params["per_token"] is True and params["stage"] == 1
    assert params["gate_mode"] == "separated"
    kw = get_flydsl_kernel_params(
        "flydsl_moe1_afp8_wfp8_bf16_t32x64x256_w2_bnt0_kw2_pt"
    )
    assert kw["per_token"] is True and kw["k_wave"] == 2 and kw["b_nt"] == 0
    # The separated form exists only as `_pt`.
    assert get_flydsl_kernel_params("flydsl_moe1_afp8_wfp8_bf16_t32x64x256") is None
    # Interleaved gate/up weights, split-K and fused-quant outputs have no `_pt`.
    for name in (
        "flydsl_moe1_afp8_wfp8_bf16_t32x64x256_gui_pt",
        "flydsl_moe1_afp8_wfp8_bf16_t32x64x256_fp8_pt",
    ):
        assert get_flydsl_kernel_params(name) is None, name


def _reference_stage1(a1, a1_scale, w1, w1_scale, topk_ids, limit=None):
    """silu(X @ W_gate.T) * (X @ W_up.T) of each route, in fp32; `limit` bounds the
    gate from above and the up value on both sides first (runtime swiglu_limit)."""
    a = a1.to(torch.float32) * a1_scale.view(-1, 1)
    w = w1.to(torch.float32) * w1_scale.view(*w1.shape[:2], 1)
    inter = w1.shape[1] // 2
    out = torch.empty(a1.shape[0], topk_ids.shape[1], inter, device=a1.device)
    for s in range(topk_ids.shape[1]):
        y = torch.einsum("tk,tnk->tn", a, w[topk_ids[:, s].long()])
        gate, up = y[:, :inter], y[:, inter:]
        if limit is not None:
            gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
        out[:, s] = torch.nn.functional.silu(gate) * up
    return out


@_GFX950
@pytest.mark.parametrize(
    "token, model_dim, inter_dim, experts, topk, tile_m, tile_n, k_wave",
    [
        (5, 1024, 256, 16, 4, 32, 64, 1),
        (37, 1024, 384, 16, 4, 32, 128, 1),  # partial last M tile, 128-aligned N
        (160, 768, 256, 8, 3, 64, 128, 1),
        (300, 1024, 512, 16, 4, 32, 64, 2),  # K split across waves
    ],
)
@pytest.mark.parametrize("swiglu_limit", [None, 1.0])
def test_per_token_stage1_matches_reference(
    token, model_dim, inter_dim, experts, topk, tile_m, tile_n, k_wave, swiglu_limit
):
    torch.manual_seed(0)
    dev = "cuda"
    a1_f = torch.randn(token, model_dim, device=dev)
    a1_f *= torch.rand(token, 1, device=dev) * 8 + 0.05
    w1_f = torch.randn(experts, 2 * inter_dim, model_dim, device=dev) / model_dim**0.5
    w1_f *= torch.rand(experts, 2 * inter_dim, 1, device=dev) * 2 + 0.1
    a1, a1_scale = aiter.pertoken_quant(a1_f, quant_dtype=dtypes.fp8)
    w1, w1_scale = aiter.pertoken_quant(w1_f, quant_dtype=dtypes.fp8)
    score = torch.randn(token, experts, device=dev)
    topk_weights, topk_ids = torch.topk(torch.softmax(score, -1), topk, dim=-1)
    topk_ids = topk_ids.to(dtypes.i32)
    topk_weights = topk_weights.to(dtypes.fp32)
    sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, _ = moe_sorting(
        topk_ids, topk_weights, experts, model_dim, dtypes.bf16, tile_m
    )
    out = torch.zeros(token, topk, inter_dim, dtype=dtypes.bf16, device=dev)
    flydsl_moe_stage1(
        a=a1,
        w1=shuffle_weight(w1, (16, 16)),
        sorted_token_ids=sorted_ids,
        sorted_expert_ids=sorted_expert_ids,
        num_valid_ids=num_valid_ids,
        out=out,
        topk=topk,
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=256,
        a_dtype="fp8",
        b_dtype="fp8",
        out_dtype="bf16",
        act="silu",
        w1_scale=w1_scale,
        a1_scale=a1_scale,
        use_async_copy=True,
        k_wave=k_wave,
        swiglu_limit=swiglu_limit,
        per_token=True,
    )
    ref = _reference_stage1(a1, a1_scale, w1, w1_scale, topk_ids, swiglu_limit)
    if swiglu_limit is not None:
        # The limit binds: without it the largest output is well above it.
        unclamped = _reference_stage1(a1, a1_scale, w1, w1_scale, topk_ids)
        assert unclamped.abs().max() > 2 * ref.abs().max()
    got = out.to(torch.float32)
    assert torch.isfinite(got).all()
    err = (got - ref).abs().max() / ref.abs().max()
    assert err < 1e-2, f"max error {err:.3e} of the largest reference value"
    cos = torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim=0)
    assert cos > 0.9999, f"cosine {cos:.6f}"


def _reference(a2, a2_scale, w2, w2_scale, topk_ids, topk_weights):
    """sum over a token's routes of routed_weight * (A2 row @ W2[expert].T), in fp32."""
    a = a2.to(torch.float32) * a2_scale.view(*a2.shape[:2], 1)
    w = w2.to(torch.float32) * w2_scale.view(*w2.shape[:2], 1)
    out = torch.zeros(a2.shape[0], w2.shape[1], dtype=torch.float32, device=a2.device)
    for s in range(a2.shape[1]):
        we = w[topk_ids[:, s].long()]  # [T, model_dim, inter_dim]
        out += topk_weights[:, s, None] * torch.einsum("tk,tnk->tn", a[:, s], we)
    return out


@_GFX950
@pytest.mark.parametrize("mode", ["atomic", "reduce"])
@pytest.mark.parametrize(
    "token, model_dim, inter_dim, experts, topk, tile_m, tile_k, sort_block_m",
    [
        (5, 1024, 384, 16, 4, 32, 128, 0),  # inter_dim only 128-aligned
        (37, 1024, 512, 16, 4, 32, 256, 0),  # partial last M tile
        (160, 768, 256, 8, 3, 64, 256, 0),
        (300, 1024, 512, 16, 4, 32, 256, 64),  # tile_m below the sort block
    ],
)
def test_per_token_stage2_matches_reference(
    mode, token, model_dim, inter_dim, experts, topk, tile_m, tile_k, sort_block_m
):
    torch.manual_seed(0)
    dev = "cuda"
    a2_f = torch.randn(token, topk, inter_dim, device=dev)
    # Rows and channels of very different magnitude, so a dropped or misplaced
    # scale shows up.
    a2_f *= torch.rand(token, topk, 1, device=dev) * 8 + 0.05
    w2_f = torch.randn(experts, model_dim, inter_dim, device=dev) / inter_dim**0.5
    w2_f *= torch.rand(experts, model_dim, 1, device=dev) * 4 + 0.1
    a2, a2_scale = aiter.pertoken_quant(a2_f, quant_dtype=dtypes.fp8)
    w2, w2_scale = aiter.pertoken_quant(w2_f, quant_dtype=dtypes.fp8)
    score = torch.randn(token, experts, device=dev)
    topk_weights, topk_ids = torch.topk(torch.softmax(score, -1), topk, dim=-1)
    topk_ids = topk_ids.to(dtypes.i32)
    topk_weights = topk_weights.to(dtypes.fp32)

    block_m = sort_block_m or tile_m
    sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, out = moe_sorting(
        topk_ids, topk_weights, experts, model_dim, dtypes.bf16, block_m
    )
    flydsl_moe_stage2(
        inter_states=a2,
        w2=shuffle_weight(w2, (16, 16)),
        sorted_token_ids=sorted_ids,
        sorted_expert_ids=sorted_expert_ids,
        num_valid_ids=num_valid_ids,
        out=out,
        topk=topk,
        tile_m=tile_m,
        tile_n=128,
        tile_k=tile_k,
        a_dtype="fp8",
        b_dtype="fp8",
        out_dtype="bf16",
        mode=mode,
        w2_scale=w2_scale,
        a2_scale=a2_scale,
        sorted_weights=sorted_weights,
        sort_block_m=sort_block_m,
        per_token=True,
    )
    ref = _reference(a2, a2_scale, w2, w2_scale, topk_ids, topk_weights)
    got = out.to(torch.float32)
    assert torch.isfinite(got).all()
    # bf16 output: 8 bits of mantissa, and the routes of a token are summed in bf16.
    err = (got - ref).abs().max() / ref.abs().max()
    assert err < 2e-2, f"max error {err:.3e} of the largest reference value"
    cos = torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim=0)
    assert cos > 0.9999, f"cosine {cos:.6f}"


@_GFX950
def test_per_token_stage2_rejects_block_scales():
    dev = "cuda"
    a2 = torch.zeros(4, 2, 256, dtype=dtypes.fp8, device=dev)
    w2 = torch.zeros(4, 256, 256, dtype=dtypes.fp8, device=dev)
    ids = torch.zeros(4, 2, dtype=dtypes.i32, device=dev)
    wts = torch.ones(4, 2, dtype=dtypes.fp32, device=dev)
    sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, out = moe_sorting(
        ids, wts, 4, 256, dtypes.bf16, 32
    )
    with pytest.raises(ValueError, match="a2_scale as fp32"):
        flydsl_moe_stage2(
            inter_states=a2,
            w2=w2,
            sorted_token_ids=sorted_ids,
            sorted_expert_ids=sorted_expert_ids,
            num_valid_ids=num_valid_ids,
            out=out,
            topk=2,
            tile_m=32,
            tile_n=128,
            tile_k=256,
            a_dtype="fp8",
            b_dtype="fp8",
            mode="atomic",
            w2_scale=torch.ones(4, 256, dtype=dtypes.fp32, device=dev),
            a2_scale=torch.ones(8, 8, dtype=torch.uint8, device=dev),
            sorted_weights=sorted_weights,
            per_token=True,
        )


@pytest.mark.parametrize(
    "model_dim,inter_dim,block_size_M,match",
    [
        (960, 512, None, "multiples of 128"),
        (4096, 192, None, "multiples of 128"),
        (4096, 512, 16, "block_size_M"),
        (4096, 512, 256, "block_size_M"),
    ],
)
def test_untuned_default_raises_without_tiles(
    model_dim, inter_dim, block_size_M, match
):
    # These calls are not handed to CK: the default raises instead of dropping
    # a K / N tail or sorting with a block the pair has no M tile for.
    from aiter.fused_moe import _pt_fp8_require_tiles

    with pytest.raises(ValueError, match=match):
        _pt_fp8_require_tiles(model_dim, inter_dim, block_size_M)


@pytest.mark.parametrize(
    "model_dim,inter_dim,block_size_M",
    [(4096, 512, None), (896, 384, 64), (2048, 1024, 128)],
)
def test_untuned_default_accepts_tiled_shapes(model_dim, inter_dim, block_size_M):
    from aiter.fused_moe import _pt_fp8_require_tiles

    _pt_fp8_require_tiles(model_dim, inter_dim, block_size_M)


def test_untuned_default_names_follow_output_dtype():
    from aiter.fused_moe import _pt_fp8_untuned_kernels

    shape = (4, 8, 128, 4096, 512)
    bf16 = _pt_fp8_untuned_kernels(*shape)
    fp16 = _pt_fp8_untuned_kernels(*shape, dtype=dtypes.fp16)
    assert bf16[:2] == (
        "flydsl_moe1_afp8_wfp8_bf16_t32x64x256_w3_pt",
        "flydsl_moe2_afp8_wfp8_bf16_t32x128x256_atomic_pt",
    )
    assert fp16[:2] == tuple(name.replace("_bf16_", "_f16_") for name in bf16[:2])
    for name in fp16[:2]:
        assert get_flydsl_kernel_params(name)["out_dtype"] == "f16"
