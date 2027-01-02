# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL MoE dispatch and both stages for per-token FP8 (`_pt` kernels)."""

import sys

import pytest
import torch

import aiter
from aiter import ActivationType, QuantType, dtypes
from aiter.fused_moe import moe_sorting
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.ops.flydsl.moe_kernels import (
    flydsl_moe_stage1,
    flydsl_moe_stage2,
    get_flydsl_kernel_params,
)
from aiter.ops.shuffle import shuffle_weight
from aiter.test_common import checkAllclose

_GFX950 = pytest.mark.skipif(
    not torch.cuda.is_available()
    or get_gfx_runtime() != "gfx950"
    or get_cu_num() != 256,
    reason="the per_Token fp8 kernels target gfx950 with 256 CUs",
)


@pytest.fixture
def tuned_pt(monkeypatch):
    """Inject a SiLU row into both the exact and activation-agnostic tables."""
    moe = sys.modules["aiter.fused_moe"]
    monkeypatch.setattr(moe, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(moe, "get_gfx", lambda: "gfx950")
    monkeypatch.setattr(moe, "get_cu_num", lambda: 256)
    monkeypatch.setenv("AITER_BYPASS_TUNE_CONFIG", "0")
    monkeypatch.setenv("AITER_FLYDSL_STAGE2_FP8", "0")
    monkeypatch.setenv("AITER_ONLINE_TUNE", "0")
    shape = (4, 1024, 512, 16, 4)
    types = (dtypes.bf16, dtypes.fp8, dtypes.fp8, QuantType.per_Token)
    key = ("gfx950", 256, *shape)
    flags = (*map(str, types), True, False)
    row = {
        "kernelName1": "flydsl_moe1_afp8_wfp8_bf16_t32x32x256_w3_pt",
        "kernelName2": "flydsl_moe2_afp8_wfp8_bf16_t32x128x256_atomic_pt",
        "block_m": 32,
        "ksplit": 0,
        "run_1stage": False,
    }
    exact = {(*key, str(ActivationType.Silu), *flags): row}
    fallback = {(*key, moe._ACT_TYPE_DISABLED_KEY, *flags): row}
    monkeypatch.setattr(moe, "cfg_2stages", (exact, fallback))

    def resolve(act=ActivationType.Silu, *, asm=False, **kw):
        if asm:
            row["kernelName1"] = (
                "_ZN5aiter47fmoe_stage1_bf16_pertokenFp8_g1u1_32x64_4tg_pf3E"
            )
        return moe.get_2stage_cfgs.__wrapped__(
            *shape, *types, True, act, False, 128, 128, **kw
        )

    return resolve


@pytest.mark.parametrize("asm", [False, True])
def test_tuned_pt_checks_layout_before_sorting(tuned_pt, asm):
    md = tuned_pt(asm=asm, block_size_M=32)
    assert md.stage2.keywords["kernelName"].endswith("_pt")
    assert (md.stage1.func.__name__ == "asm_stage1") == asm
    for stage in (md.stage2,) if asm else (md.stage1, md.stage2):
        assert stage.keywords["inter_dim_pad"] == stage.keywords["model_dim_pad"] == 0
    for pin in (16, 64):
        with pytest.raises(ValueError, match="block_size_M"):
            tuned_pt(asm=asm, block_size_M=pin)
    for weights in ({"is_shuffled": False}, {"opus_weights_shuffled": False}):
        with pytest.raises(RuntimeError, match="both w1 and w2"):
            tuned_pt(asm=asm, **weights)


def test_tuned_pt_does_not_reuse_asm_for_swiglu(tuned_pt):
    md = tuned_pt(ActivationType.Swiglu, asm=True, swiglu_limit=1.0)
    assert md.stage1.keywords["kernelName"].endswith("_pt")
    assert md.stage1.keywords["activation"] == ActivationType.Swiglu


@pytest.mark.parametrize("asm", [False, True])
def test_situ_does_not_inherit_a_silu_pt_row(tuned_pt, asm):
    md = tuned_pt(ActivationType.Situv2, asm=asm)
    assert md.stage1.func.__name__ == "ck_moe_stage1"


def test_pt_route_output_agrees_with_sorting(monkeypatch, tuned_pt):
    from aiter.moev2.segments.flydsl import (
        _stage2_runtime_uses_route_reduce,
        _stage2_uses_fp8_route_output,
    )

    stage = tuned_pt().stage2
    monkeypatch.setenv("AITER_FLYDSL_STAGE2_FP8", "1")
    monkeypatch.setenv("AITER_FLYDSL_FORCE_REDUCE", "0")
    assert not _stage2_runtime_uses_route_reduce(stage, 4, 1024)
    assert not _stage2_uses_fp8_route_output(stage)
    assert _stage2_runtime_uses_route_reduce(stage, 4, 1024, force_reduce=True)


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
        "flydsl_moe2_afp8_wfp8_bf16_t32x128x256_reduce_fp8_pt",
        "flydsl_moe2_afp8_wfp8_bf16_t32x128x256_reduce_fp4_pt",
    ],
)
def test_pt_name_rejects_incompatible_formats(name):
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
        "flydsl_moe1_afp8_wfp8_bf16_t32x32x256_kw2_pt",
        "flydsl_moe1_afp8_wfp8_bf16_t32x64x256_kw0_pt",
        "flydsl_moe1_afp8_wfp8_bf16_t32x64x256_sbm64_pt",
        "flydsl_moe2_afp8_wfp8_bf16_t32x128x256_reduce_kw2_pt",
    ):
        assert get_flydsl_kernel_params(name) is None, name


def test_per_token_stage1_rejects_partial_gate_tile():
    # The final N tile would cross from gate channels into up channels.
    ids = torch.zeros(64, dtype=dtypes.i32, device="cpu")
    with pytest.raises(ValueError, match="inter_dim=384.*tile_n=256"):
        flydsl_moe_stage1(
            a=torch.empty(1, 1024, dtype=dtypes.fp8, device="cpu"),
            w1=torch.empty(1, 768, 1024, dtype=dtypes.fp8, device="cpu"),
            sorted_token_ids=ids,
            sorted_expert_ids=ids[:1],
            num_valid_ids=ids[:2],
            topk=1,
            tile_m=64,
            tile_n=256,
            tile_k=256,
            a_dtype="fp8",
            b_dtype="fp8",
            out_dtype="bf16",
            per_token=True,
        )


def _strided_scale(scale):
    # A paired scale buffer can leave a stride of two even after view(-1).
    return torch.stack((scale, torch.zeros_like(scale)), -1)[..., 0]


def _check_elements(out, ref, msg, *, tol=1e-2, max_mismatch=0.0):
    """Use the FP32 oracle as the reference operand of torch.isclose."""
    got = out.float()
    assert got.shape == ref.shape and ref.dtype == torch.float32
    assert torch.isfinite(got).all() and torch.isfinite(ref).all(), msg
    ratio = checkAllclose(
        got, ref, rtol=tol, atol=tol, tol_err_ratio=max_mismatch, msg=msg
    )
    assert ratio <= max_mismatch, (
        f"{msg}: {ratio:.4%} mismatches exceed {max_mismatch:.4%}, "
        f"max absolute error {(got - ref).abs().max():.3e}"
    )


def _record_compile(monkeypatch, stage):
    """Observe the actual specialization while running the real kernel."""
    from aiter.ops.flydsl.kernels import mixed_moe_gemm_2stage as kernels

    name = f"compile_mixed_moe_gemm{stage}"
    compile_kernel = getattr(kernels, name)
    options = {}

    def record(**kwargs):
        options.update(kwargs)
        return compile_kernel(**kwargs)

    monkeypatch.setattr(kernels, name, record)
    return options


def _reference_stage1(
    a1,
    a1_scale,
    w1,
    w1_scale,
    topk_ids,
    limit=None,
    weights=None,
    act=ActivationType.Silu,
):
    """Evaluate the routed gate and up projections and activation in FP32."""
    a = a1.to(torch.float32) * a1_scale.view(-1, 1)
    w = w1.to(torch.float32) * w1_scale.view(*w1.shape[:2], 1)
    inter = w1.shape[1] // 2
    out = torch.empty(
        a1.shape[0], topk_ids.shape[1], inter, device=a1.device, dtype=torch.float32
    )
    for s in range(topk_ids.shape[1]):
        y = torch.einsum("tk,tnk->tn", a, w[topk_ids[:, s].long()])
        if weights is not None:
            y *= weights[:, s, None]
        gate, up = y[:, :inter], y[:, inter:]
        if limit is not None:
            gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
        if act == ActivationType.Silu:
            out[:, s] = torch.nn.functional.silu(gate) * up
        elif act == ActivationType.Swiglu:
            out[:, s] = gate * torch.sigmoid(1.702 * gate) * (up + 1)
        else:
            approx = "tanh" if act == ActivationType.GeluTanh else "none"
            out[:, s] = torch.nn.functional.gelu(gate, approximate=approx) * up
    return out


@_GFX950
@pytest.mark.parametrize(
    "token, model_dim, inter_dim, experts, topk, tile_m, tile_n, k_wave, schedule",
    [
        (5, 1024, 256, 16, 4, 32, 64, 1, "_pt_n16"),
        (37, 1024, 384, 16, 4, 32, 128, 1, None),
        (160, 768, 256, 8, 3, 64, 128, 1, None),
        (300, 1024, 512, 16, 4, 32, 64, 2, None),
        (2, 1024, 512, 24, 9, 32, 64, 1, "_pt_split_tokens"),
        (4, 1024, 512, 40, 9, 32, 64, 1, "_pt_prefetch"),
        (3, 896, 384, 8, 2, 32, 64, 1, "_pt_k128"),
        (5, 384, 256, 16, 4, 32, 64, 2, None),  # pad K to 512 before splitting
        (5, 640, 384, 16, 4, 32, 64, 2, None),  # each K-wave needs full K256 tiles
        (2, 1024, 512, 16, 4, 32, 128, 1, "_pt_n16"),
    ],
)
@pytest.mark.parametrize("swiglu_limit", [None, 1.0])
def test_per_token_stage1_matches_reference(
    monkeypatch,
    token,
    model_dim,
    inter_dim,
    experts,
    topk,
    tile_m,
    tile_n,
    k_wave,
    schedule,
    swiglu_limit,
):
    options = _record_compile(monkeypatch, 1)
    # Keep rounding headroom on the unclamped FP16 K128 tail.
    torch.manual_seed(1 if schedule == "_pt_k128" and swiglu_limit is None else 0)
    dev = "cuda"
    a1_f = torch.randn(token, model_dim, device=dev)
    a1_f *= torch.rand(token, 1, device=dev) * 8 + 0.05
    w1_f = torch.randn(experts, 2 * inter_dim, model_dim, device=dev) / model_dim**0.5
    w1_f *= torch.rand(experts, 2 * inter_dim, 1, device=dev) * 2 + 0.1
    a1, a1_scale = aiter.pertoken_quant(a1_f, quant_dtype=dtypes.fp8)
    w1, w1_scale = aiter.pertoken_quant(w1_f, quant_dtype=dtypes.fp8)
    if k_wave > 1:
        a1_scale, w1_scale = _strided_scale(a1_scale), _strided_scale(w1_scale)
    score = torch.randn(token, experts, device=dev)
    topk_weights, topk_ids = torch.topk(torch.softmax(score, -1), topk, dim=-1)
    topk_ids = topk_ids.to(dtypes.i32)
    topk_weights = topk_weights.to(dtypes.fp32)
    weighted = schedule == "_pt_k128"
    dtype = dtypes.fp16 if weighted else dtypes.bf16
    sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, _ = moe_sorting(
        topk_ids, topk_weights, experts, model_dim, dtype, tile_m
    )
    out = torch.full((token, topk, inter_dim), torch.nan, dtype=dtype, device=dev)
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
        out_dtype="f16" if dtype == dtypes.fp16 else "bf16",
        act="silu",
        sorted_weights=sorted_weights if weighted else None,
        w1_scale=w1_scale,
        a1_scale=a1_scale,
        use_async_copy=True,
        k_wave=k_wave,
        swiglu_limit=swiglu_limit,
        per_token=True,
    )
    assert options["per_token"]
    if schedule:
        assert options.get(schedule), options
    if k_wave > 1:
        assert options["model_dim"] % (256 * k_wave) == 0
    if tile_n == 128 and schedule == "_pt_n16":
        assert options["tile_n"] == 64
    weights = topk_weights if weighted else None
    ref = _reference_stage1(a1, a1_scale, w1, w1_scale, topk_ids, swiglu_limit, weights)
    if swiglu_limit is not None:
        # The limit binds: without it the largest output is well above it.
        unclamped = _reference_stage1(
            a1, a1_scale, w1, w1_scale, topk_ids, weights=weights
        )
        assert unclamped.abs().max() > 2 * ref.abs().max()
    # Each route is rounded once on store. FP16 has three more fraction bits.
    _check_elements(out, ref, "stage 1", tol=1e-3 if dtype == dtypes.fp16 else 1e-2)


def _reference_stage2(a2, a2_scale, w2, w2_scale, topk_ids, topk_weights):
    """FP32 sum and sum of absolute route contributions for each output element."""
    a = a2.to(torch.float32) * a2_scale.view(*a2.shape[:2], 1)
    w = w2.to(torch.float32) * w2_scale.view(*w2.shape[:2], 1)
    out = torch.zeros(a2.shape[0], w2.shape[1], dtype=torch.float32, device=a2.device)
    magnitudes = torch.zeros_like(out)
    for s in range(a2.shape[1]):
        we = w[topk_ids[:, s].long()]  # [T, model_dim, inter_dim]
        route = topk_weights[:, s, None] * torch.einsum("tk,tnk->tn", a[:, s], we)
        out += route
        magnitudes += route.abs()
    return out, magnitudes


@_GFX950
@pytest.mark.parametrize(
    "act,dtype,doweight",
    [
        (ActivationType.Silu, dtypes.fp16, True),
        (ActivationType.Swiglu, dtypes.bf16, False),
        (ActivationType.Gelu, dtypes.fp16, False),
        (ActivationType.GeluTanh, dtypes.bf16, True),
    ],
)
def test_per_token_fused_moe(monkeypatch, act, dtype, doweight):
    """The public v2 entry runs both stages itself, including EP and padding."""
    from aiter.fused_moe import fused_moe, get_2stage_cfgs
    from aiter.moev2 import hooks

    torch.manual_seed(7)
    dev = "cuda"
    t, h, i, e, k = 3, 896, 384, 4, 2
    pad = 128
    limit = 1.75 if act in (ActivationType.Silu, ActivationType.Swiglu) else None
    x = torch.randn(t, h, device=dev)
    g = torch.randn(e, 2 * i, h, device=dev) / h**0.5
    w = torch.randn(e, h, i, device=dev) / i**0.5
    x[:, -pad:] = 0
    g[:, :, -pad:] = 0
    g.view(e, 2, i, h)[:, :, -pad:, :] = 0
    w[:, -pad:, :] = 0
    w[:, :, -pad:] = 0
    a1, sx = aiter.pertoken_quant(x, quant_dtype=dtypes.fp8)
    w1, s1 = aiter.pertoken_quant(g, quant_dtype=dtypes.fp8)
    w2, s2 = aiter.pertoken_quant(w, quant_dtype=dtypes.fp8)
    weights = torch.rand(t, k, device=dev)
    ids = torch.tensor([[0, 1], [2, 4], [4, 6]], device=dev, dtype=dtypes.i32)
    mask = (torch.arange(2 * e, device=dev) % 2 == 0).int()
    local = torch.tensor([t - 1], device=dev, dtype=dtypes.i32)
    out = torch.full((t, h), torch.nan, device=dev, dtype=dtype)
    with monkeypatch.context() as patch, hooks.set_kernel_bench_callable() as calls:
        patch.setenv("AITER_MOEV2", "on")
        patch.setenv("AITER_FLYDSL_FORCE_REDUCE", "1")
        patch.setenv("AITER_ONLINE_TUNE", "0")
        options = [_record_compile(patch, stage) for stage in (1, 2)]
        get_2stage_cfgs.cache_clear()
        result = fused_moe(
            a1,
            shuffle_weight(w1, (16, 16)),
            shuffle_weight(w2, (16, 16)),
            weights,
            ids,
            expert_mask=mask,
            num_local_tokens=local,
            hidden_pad=pad,
            intermediate_pad=pad,
            activation=act,
            quant_type=QuantType.per_Token,
            doweight_stage1=doweight,
            dtype=dtype,
            swiglu_limit=limit,
            a1_scale=sx,
            w1_scale=s1,
            w2_scale=s2,
            output=out,
        )
    get_2stage_cfgs.cache_clear()
    assert [stage for stage, _ in calls] == ["stage1", "stage2"]
    assert all(p["per_token"] for p in options) and not options[1]["accumulate"]
    assert result.data_ptr() == out.data_ptr() and torch.isfinite(out).all()

    # Only even-numbered experts are local. Ignore remote slots and the
    # final token when reducing. A route weight belongs to just one stage.
    local_ids = ids // 2
    mid = _reference_stage1(
        a1, sx, w1, s1, local_ids, limit, weights if doweight else None, act
    )
    a2, sa = aiter.pertoken_quant(mid.to(dtype), quant_dtype=dtypes.fp8)
    live = mask[ids.long()].float()
    live[-1] = 0
    ref, _ = _reference_stage2(
        a2, sa, w2, s2, local_ids, live if doweight else weights * live
    )
    _check_elements(out, ref, f"fused MoE {act} {dtype}")
    got = out.float()
    diff = (ref - got).square().sum() / (ref.square() + got.square()).sum()
    assert diff < 1e-3 and not out[-1].count_nonzero()


@_GFX950
@pytest.mark.parametrize("mode", ["atomic", "reduce"])
@pytest.mark.parametrize(
    "token, model_dim, inter_dim, experts, topk, tile_m, tile_k, sort_block_m",
    [
        (2, 3072, 256, 16, 8, 32, 256, 0),  # fused route reduction
        (5, 1024, 384, 16, 4, 32, 128, 0),  # inter_dim only 128-aligned
        (37, 1024, 512, 16, 4, 32, 256, 0),  # partial last M tile
        (160, 768, 256, 8, 3, 64, 256, 0),
        (300, 1024, 512, 16, 4, 32, 256, 64),  # tile_m below the sort block
    ],
)
def test_per_token_stage2_matches_reference(
    monkeypatch,
    mode,
    token,
    model_dim,
    inter_dim,
    experts,
    topk,
    tile_m,
    tile_k,
    sort_block_m,
):
    options = _record_compile(monkeypatch, 2)
    monkeypatch.setenv("AITER_FLYDSL_FORCE_REDUCE", "0")
    if tile_k == 128:
        monkeypatch.setenv("AITER_FLYDSL_STAGE2_FP8", "1")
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
    if sort_block_m:
        a2_scale, w2_scale = _strided_scale(a2_scale), _strided_scale(w2_scale)
    score = torch.randn(token, experts, device=dev)
    topk_weights, topk_ids = torch.topk(torch.softmax(score, -1), topk, dim=-1)
    topk_ids = topk_ids.to(dtypes.i32)
    topk_weights = topk_weights.to(dtypes.fp32)
    if token == 2:
        # One token repeats an expert, the other keeps every slot.
        topk_ids[0, 1] = topk_ids[0, 0]

    block_m = sort_block_m or tile_m
    sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, out = moe_sorting(
        topk_ids, topk_weights, experts, model_dim, dtypes.bf16, block_m
    )
    if mode == "reduce":
        out.fill_(torch.nan)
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
    assert options["per_token"]
    assert options.get("_pt_reduce_tokens", 0) == (
        2 if mode == "reduce" and token == 2 else 0
    )
    if token == 2:
        # Opus sorting keeps one of the two routes. Either slot can win.
        encoded = torch.arange(token, device=dev)[:, None] | (
            torch.arange(topk, device=dev) << 24
        )
        live_ids = sorted_ids[: num_valid_ids[0].item()]
        live = (encoded[..., None] == live_ids).any(-1)
        assert live[0, :2].sum() == 1 and live[0, 2:].all() and live[1].all()
        topk_weights = topk_weights * live
    ref, magnitudes = _reference_stage2(
        a2, a2_scale, w2, w2_scale, topk_ids, topk_weights
    )
    _check_stage2_elements(out, ref, magnitudes, topk, mode)


def _check_stage2_elements(out, ref, magnitudes, topk, mode):
    # BF16 atomics round each partial sum. Reduction adds rounded routes in
    # FP32. Allow a small fraction per slot for cancellation at either sign.
    atomic = mode == "atomic"
    _check_elements(
        out, ref, f"stage 2 {mode}", max_mismatch=topk * (0.0025 if atomic else 0.001)
    )
    # Even a single outlier must fit the rounding budget for its own routes.
    # This stays meaningful when their sum is close to zero.
    bound = 1e-5 + (0.02 if atomic else 0.01) * magnitudes
    excess = (out.float() - ref).abs() - bound
    assert excess.max() <= 0, f"{mode} worst excess {excess.max():.3e}"


@_GFX950
@pytest.mark.parametrize("stage, mode", [(1, None), (2, "atomic"), (2, "reduce")])
@pytest.mark.parametrize("operand", ["activation", "weight"])
@pytest.mark.parametrize("layout", ["slice", "transpose"])
def test_per_token_strided_operand(stage, mode, operand, layout):
    """Only change storage strides, including for the already shuffled weights."""
    torch.manual_seed(0)
    t, h, i, e, k = 5, 1024, 128, 16, 4
    a_shape = (t, h) if stage == 1 else (t, k, i)
    w_shape = (e, 2 * i, h) if stage == 1 else (e, h, i)
    a, sa = aiter.pertoken_quant(
        torch.randn(a_shape, device="cuda"), quant_dtype=dtypes.fp8
    )
    w, sw = aiter.pertoken_quant(
        torch.randn(w_shape, device="cuda") / w_shape[-1] ** 0.5,
        quant_dtype=dtypes.fp8,
    )
    weights, ids = torch.randn(t, e, device="cuda").softmax(-1).topk(k)
    ids = ids.int()
    sid, routed, experts, valid, out = moe_sorting(ids, weights, e, h, dtypes.bf16, 32)
    x, packed = a, shuffle_weight(w, (16, 16))
    raw = (x if operand == "activation" else packed).view(torch.uint8)
    if layout == "slice":
        # The stride survives view(-1). Fill the gaps with zero bytes.
        view = torch.stack((raw, torch.zeros_like(raw)), -1)[..., 0]
    else:
        view = raw.transpose(0, 1).contiguous().transpose(0, 1)
    assert not view.is_contiguous()
    if operand == "activation":
        x = view.view(dtypes.fp8)
    else:
        packed = view.view(dtypes.fp8)
    args = {
        "sorted_token_ids": sid,
        "sorted_expert_ids": experts,
        "num_valid_ids": valid,
        "topk": k,
        "tile_m": 32,
        "a_dtype": "fp8",
        "b_dtype": "fp8",
        "out_dtype": "bf16",
        "per_token": True,
    }
    if stage == 1:
        out = torch.full((t, k, i), torch.nan, device="cuda", dtype=dtypes.bf16)
        flydsl_moe_stage1(
            a=x,
            w1=packed,
            out=out,
            a1_scale=sa,
            w1_scale=sw,
            tile_n=64,
            tile_k=256,
            act="silu",
            use_async_copy=True,
            **args,
        )
        _check_elements(out, _reference_stage1(a, sa, w, sw, ids), "strided stage 1")
    else:
        flydsl_moe_stage2(
            inter_states=x,
            w2=packed,
            out=out,
            a2_scale=sa,
            w2_scale=sw,
            tile_n=128,
            tile_k=128,
            sorted_weights=routed,
            mode=mode,
            **args,
        )
        ref, magnitudes = _reference_stage2(a, sa, w, sw, ids, weights)
        _check_stage2_elements(out, ref, magnitudes, k, mode)


@_GFX950
@pytest.mark.parametrize("stage", ["stage1", "atomic", "reduce"])
def test_per_token_rejects_strided_output(stage):
    """A stride-two view can flatten, but the launch would write into its gaps."""
    ids = torch.zeros(1, 1, device="cuda", dtype=dtypes.i32)
    sid, sw, experts, valid, _ = moe_sorting(
        ids, torch.ones_like(ids, dtype=dtypes.fp32), 4, 256, dtypes.bf16, 32
    )
    shape = (1, 1, 128) if stage == "stage1" else (1, 256)
    storage = torch.zeros(*shape, 2, device="cuda", dtype=dtypes.bf16)
    out = storage[..., 0]
    assert out.view(-1).stride() == (2,)
    args = {
        "sorted_token_ids": sid,
        "sorted_expert_ids": experts,
        "num_valid_ids": valid,
        "out": out,
        "b_dtype": "fp8",
        "per_token": True,
    }
    with pytest.raises(ValueError, match="out must be contiguous"):
        if stage == "stage1":
            flydsl_moe_stage1(
                a=torch.ones(1, 256, device="cuda").to(dtypes.fp8),
                w1=torch.ones(4, 256, 256, device="cuda").to(dtypes.fp8),
                a1_scale=torch.ones(1, device="cuda"),
                w1_scale=torch.ones(4, 256, device="cuda"),
                tile_n=64,
                use_async_copy=True,
                **args,
            )
        else:
            flydsl_moe_stage2(
                inter_states=torch.ones(1, 1, 128, device="cuda").to(dtypes.fp8),
                w2=torch.ones(4, 256, 128, device="cuda").to(dtypes.fp8),
                a2_scale=torch.ones(1, 1, device="cuda"),
                w2_scale=torch.ones(4, 256, device="cuda"),
                tile_k=128,
                mode=stage,
                sorted_weights=sw,
                **args,
            )
    assert not storage.count_nonzero()


@_GFX950
@pytest.mark.parametrize("with_ids", [False, True])
def test_per_token_reduce_skips_unwritten_slots(monkeypatch, with_ids):
    """Exercise the non-fused reduce path with duplicate and nonlocal routes."""
    dev = "cuda"
    t, h, i, e, k = 3, 512, 128, 4, 2
    ids = torch.tensor([[0, 0], [2, 1], [2, 3]], dtype=dtypes.i32, device=dev)
    weights = torch.ones((t, k), device=dev)
    local = torch.tensor([2], dtype=dtypes.i32, device=dev)
    sid, sw, experts, valid, out = moe_sorting(
        ids, weights, e, h, dtypes.fp16, 32, num_local_tokens=local
    )
    # Poison the per-slot scratch to make a missing write deterministic.
    empty = torch.empty

    def poison(*args, **kwargs):
        buf = empty(*args, **kwargs)
        if buf.shape == (t * k * h,) and buf.dtype == dtypes.fp16:
            buf.fill_(torch.nan)
        return buf

    monkeypatch.setattr(torch, "empty", poison)
    flydsl_moe_stage2(
        inter_states=torch.ones(t, k, i, device=dev).to(dtypes.fp8),
        w2=shuffle_weight(torch.ones(e, h, i, device=dev).to(dtypes.fp8), (16, 16)),
        sorted_token_ids=sid,
        sorted_expert_ids=experts,
        num_valid_ids=valid,
        out=out,
        topk=k,
        tile_m=32,
        tile_n=128,
        tile_k=128,
        a_dtype="fp8",
        b_dtype="fp8",
        out_dtype="f16",
        mode="reduce",
        w2_scale=torch.ones(e, h, device=dev),
        a2_scale=torch.ones(t, k, device=dev),
        sorted_weights=sw,
        per_token=True,
        topk_ids=ids if with_ids else None,
        use_valid_token_count=True,
    )
    # The sort keeps one copy of expert 0. Token 2 is outside the local prefix.
    expected = torch.tensor([i, 2 * i, 0], dtype=dtypes.fp16, device=dev)
    torch.testing.assert_close(out, expected[:, None].expand_as(out), rtol=0, atol=0)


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

    shape = (4, 8, 128, 512)
    bf16 = _pt_fp8_untuned_kernels(*shape)
    fp16 = _pt_fp8_untuned_kernels(*shape, dtype=dtypes.fp16)
    assert bf16[:2] == (
        "flydsl_moe1_afp8_wfp8_bf16_t32x64x256_w3_pt",
        "flydsl_moe2_afp8_wfp8_bf16_t32x128x256_atomic_pt",
    )
    assert fp16[:2] == tuple(name.replace("_bf16_", "_f16_") for name in bf16[:2])
    for name in fp16[:2]:
        assert get_flydsl_kernel_params(name)["out_dtype"] == "f16"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
