# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Dispatch-only coverage for non-256-aligned MXFP4 MoE shapes."""

import functools
from types import SimpleNamespace

import pytest
import torch

import aiter
import aiter.fused_moe as fused_moe_module
import aiter.moev2.segments.flydsl as flydsl_segment
from aiter import ActivationType, QuantType, dtypes
from aiter.fused_moe import cktile_moe_stage2, get_2stage_cfgs
from aiter.ops.flydsl.moe_common import GateMode, a16wmix_w_layout
from aiter.ops.shuffle import shuffle_scale

_SKIP = pytest.mark.skipif(
    fused_moe_module.get_gfx_runtime() not in ("gfx942", "gfx950"),
    reason="CDNA (gfx942/gfx950) required for MXFP4 MoE dispatch",
)

MODEL_DIM = 6144
INTER_DIM = 384
E = 32
TOPK = 4
TOKEN = 32


def _stage_backend(fn):
    target = fn.func if isinstance(fn, functools.partial) else fn
    name = getattr(target, "__name__", str(target))
    if "flydsl" in name:
        return "flydsl"
    if "cktile" in name:
        return "cktile"
    return name


def _tuned_key(
    inter_dim=INTER_DIM,
    activation=ActivationType.Swiglu,
    q_dtype_a=dtypes.bf16,
    *,
    model_dim=MODEL_DIM,
    experts=E,
    topk=TOPK,
    token=TOKEN,
    q_dtype_w=dtypes.fp4x2,
):
    return (
        fused_moe_module.get_gfx_runtime(),
        fused_moe_module.get_cu_num(),
        token,
        model_dim,
        inter_dim,
        experts,
        topk,
        str(activation),
        str(dtypes.bf16),
        str(q_dtype_a),
        str(q_dtype_w),
        str(QuantType.per_1x32),
        True,
        False,
    )


def _dispatch(
    *,
    model_dim=MODEL_DIM,
    inter_dim=INTER_DIM,
    gate_mode=GateMode.SEPARATED,
    q_dtype_a=dtypes.bf16,
    both_weights_shuffled=True,
    dtype=dtypes.bf16,
    activation=ActivationType.Swiglu,
    has_stage1_bias=False,
    has_stage2_bias=False,
    gate_up_interleave=None,
    block_size_M=None,
    is_ep=False,
    token=TOKEN,
    swiglu_limit=None,
    q_dtype_w=dtypes.fp4x2,
):
    get_2stage_cfgs.cache_clear()
    return get_2stage_cfgs(
        token,
        model_dim,
        inter_dim,
        E,
        TOPK,
        dtype,
        q_dtype_a,
        q_dtype_w,
        QuantType.per_1x32,
        True,
        activation,
        False,
        0,
        0,
        is_shuffled=True,
        gate_mode=gate_mode,
        has_stage1_bias=has_stage1_bias,
        has_stage2_bias=has_stage2_bias,
        gate_up_interleave=gate_up_interleave,
        opus_weights_shuffled=both_weights_shuffled,
        block_size_M=block_size_M,
        is_ep=is_ep,
        swiglu_limit=swiglu_limit,
    )


@_SKIP
@pytest.mark.parametrize(
    ("inter_dim", "want"),
    [
        (128, "flydsl"),
        (192, "cktile"),
        (256, "cktile"),
        (320, "cktile"),
        (384, "flydsl"),
        (512, "cktile"),
        (640, "flydsl"),
        (768, "cktile"),
    ],
)
def test_mxfp4_swiglu_dispatch_by_inter_dim_alignment(inter_dim, want):
    meta = _dispatch(inter_dim=inter_dim)
    got = (_stage_backend(meta.stage1), _stage_backend(meta.stage2))
    assert got == (want, want)


@_SKIP
@pytest.mark.parametrize(
    "kwargs",
    [
        {"gate_mode": GateMode.INTERLEAVE},
        {"model_dim": 1152},
    ],
)
def test_mxfp4_swiglu_does_not_reroute_to_unsupported_a16w4(kwargs):
    meta = _dispatch(**kwargs)
    assert _stage_backend(meta.stage2) == "cktile"


@_SKIP
@pytest.mark.parametrize(
    ("q_dtype_a", "gate_mode", "want"),
    [
        (dtypes.bf16, GateMode.SEPARATED, "flydsl"),
        (dtypes.bf16, GateMode.INTERLEAVE, "cktile"),
        (dtypes.fp4x2, GateMode.SEPARATED, "flydsl"),
        (dtypes.fp4x2, GateMode.INTERLEAVE, "cktile"),
        (dtypes.fp8, GateMode.SEPARATED, "cktile"),
        (dtypes.fp8, GateMode.INTERLEAVE, "cktile"),
    ],
)
def test_mxfp4_swiglu_fallback_matches_weight_layout(q_dtype_a, gate_mode, want):
    if (
        q_dtype_a == dtypes.fp8
        and gate_mode == GateMode.SEPARATED
        and fused_moe_module.get_gfx_runtime() == "gfx950"
    ):
        # FlyDSL's fp8 stage 1 reads gate/up interleaved only, and CK-Tile builds
        # no fp8 split-K.
        with pytest.raises(ValueError, match="gate/up-interleaved preshuffled w1"):
            _dispatch(q_dtype_a=q_dtype_a, gate_mode=gate_mode)
        return
    meta = _dispatch(q_dtype_a=q_dtype_a, gate_mode=gate_mode)
    assert _stage_backend(meta.stage2) == want


@_SKIP
def test_mxfp4_swiglu_fp16_output_does_not_use_a16w4():
    meta = _dispatch(dtype=dtypes.fp16)
    assert _stage_backend(meta.stage2) == "cktile"


@_SKIP
def test_mxfp4_swiglu_split_k_does_not_bypass_reroute(monkeypatch):
    monkeypatch.setenv("AITER_KSPLIT", "2")
    fused_moe_module.get_ksplit.cache_clear()
    get_2stage_cfgs.cache_clear()
    try:
        meta = _dispatch()
    finally:
        fused_moe_module.get_ksplit.cache_clear()
        get_2stage_cfgs.cache_clear()

    assert _stage_backend(meta.stage2) == "flydsl"


@_SKIP
def test_mxfp4_takeover_requires_both_weights_shuffled():
    meta = _dispatch(both_weights_shuffled=False)
    assert _stage_backend(meta.stage2) == "cktile"


# SiLU with bf16 activations and MXFP4 weights has no CK2stages instance, and
# CK-Tile's stage 2 needs inter_dim % 256 == 0: on gfx950 it runs on the a16w4
# FlyDSL kernels in either gate/up layout (Qwen3-30B-A3B: 384 at TP2, 768 at TP1).
@_SKIP
@pytest.mark.parametrize("inter_dim", [384, 512, 768])
@pytest.mark.parametrize(
    ("gate_mode", "gate_up_interleave"),
    [
        (GateMode.SEPARATED, False),
        (GateMode.SEPARATED, None),
        (GateMode.INTERLEAVE, True),
        (GateMode.INTERLEAVE, None),
    ],
    ids=["separated", "separated-untagged", "interleave", "interleave-untagged"],
)
def test_mxfp4_silu_bf16_dispatches_to_a16w4_flydsl(
    monkeypatch, inter_dim, gate_mode, gate_up_interleave
):
    monkeypatch.setattr(fused_moe_module, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(fused_moe_module, "cfg_2stages", ({}, {}))
    try:
        meta = _dispatch(
            model_dim=2048,
            inter_dim=inter_dim,
            activation=ActivationType.Silu,
            gate_mode=gate_mode,
            gate_up_interleave=gate_up_interleave,
        )
    finally:
        get_2stage_cfgs.cache_clear()
    assert meta.stage1.func is fused_moe_module._flydsl_stage1_wrapper
    assert meta.stage2.func is fused_moe_module._flydsl_stage2_wrapper
    assert meta.stage1.keywords["kernelName"].startswith("flydsl_moe1_abf16_wfp4_")
    assert meta.stage2.keywords["kernelName"].startswith("flydsl_moe2_abf16_wfp4_")
    assert meta.stage1.keywords["activation"] == ActivationType.Silu
    assert meta.stage1.keywords["gate_mode"] == gate_mode.value


@_SKIP
@pytest.mark.parametrize(
    ("gfx", "kwargs"),
    [
        ("gfx942", {}),
        ("gfx950", {"q_dtype_a": dtypes.fp4x2}),
        ("gfx950", {"q_dtype_a": dtypes.fp8, "gate_mode": GateMode.INTERLEAVE}),
        ("gfx950", {"gate_up_interleave": True}),
        ("gfx950", {"gate_mode": GateMode.INTERLEAVE, "gate_up_interleave": False}),
        ("gfx950", {"both_weights_shuffled": False}),
        ("gfx950", {"dtype": dtypes.fp16}),
        ("gfx950", {"is_ep": True}),
        ("gfx950", {"has_stage1_bias": True}),
        ("gfx950", {"has_stage2_bias": True}),
    ],
    ids=[
        "gfx942",
        "a4w4",
        "a8w4",
        "separated-mode-interleaved-tag",
        "interleave-mode-separated-tag",
        "half-shuffled",
        "fp16-output",
        "ep",
        "bias1",
        "bias2",
    ],
)
def test_mxfp4_silu_keeps_route_outside_a16w4(monkeypatch, gfx, kwargs):
    monkeypatch.setattr(fused_moe_module, "get_gfx_runtime", lambda: gfx)
    monkeypatch.setattr(fused_moe_module, "cfg_2stages", ({}, {}))
    try:
        meta = _dispatch(model_dim=2048, activation=ActivationType.Silu, **kwargs)
    finally:
        get_2stage_cfgs.cache_clear()
    stage1_kn = getattr(meta.stage1, "keywords", {}).get("kernelName", "")
    assert not str(stage1_kn).startswith("flydsl_moe1_abf16_")
    assert "gate_mode" not in getattr(meta.stage1, "keywords", {})


class _Stage(Exception):
    pass


# Stage 1 of the a16w4 port reads bf16 A and stage 2 its bf16 sorted intermediate:
# neither operand may be quantized to MXFP4 on the way.
@_SKIP
@pytest.mark.parametrize("gate_mode", [GateMode.SEPARATED, GateMode.INTERLEAVE])
def test_silu_a16w4_keeps_both_operands_bf16(monkeypatch, gate_mode):
    experts, topk, model_dim, inter_dim, tokens, block_m = 4, 2, 256, 256, 4, 32
    monkeypatch.setattr(fused_moe_module, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(fused_moe_module, "cfg_2stages", ({}, {}))
    seen = {}
    sorted_size = experts * block_m

    def stage1(a1, *args, a1_scale=None, **kwargs):
        seen["stage1"] = (a1.dtype, tuple(a1.shape), a1_scale)
        seen["gate_mode"] = kwargs.get("gate_mode")
        return torch.zeros((sorted_size, inter_dim), dtype=dtypes.bf16)

    def stage2(a2, *args, a2_scale=None, **kwargs):
        seen["stage2"] = (a2.dtype, tuple(a2.shape), a2_scale)
        raise _Stage

    monkeypatch.setattr(fused_moe_module, "_flydsl_stage1_wrapper", stage1)
    monkeypatch.setattr(fused_moe_module, "_flydsl_stage2_wrapper", stage2)
    get_2stage_cfgs.cache_clear()
    hidden, w1, w2, weights, ids = _a16w4_call_tensors(
        tokens=tokens,
        experts=experts,
        topk=topk,
        model_dim=model_dim,
        inter_dim=inter_dim,
    )
    try:
        with pytest.raises(_Stage):
            fused_moe_module.fused_moe_2stages(
                hidden,
                w1,
                w2,
                topk,
                ids,
                weights,
                ids,
                ids,
                torch.empty_like(hidden),
                True,
                block_m,
                activation=ActivationType.Silu,
                quant_type=QuantType.per_1x32,
                q_dtype_a=dtypes.bf16,
                q_dtype_w=dtypes.fp4x2,
                gate_mode=gate_mode.value,
            )
    finally:
        get_2stage_cfgs.cache_clear()
    assert seen["stage1"] == (dtypes.bf16, (tokens, model_dim), None)
    assert seen["gate_mode"] == gate_mode.value
    assert seen["stage2"] == (dtypes.bf16, (sorted_size, inter_dim), None)


# At the smallest decode batches CK-Tile's split-K runs SiLU calls with interleaved
# weights, in bf16 too and faster than the a16w4 kernels, and with an expert mask, which
# those do not run. The a16w4 kernels take the calls it cannot run and the larger batches.
@_SKIP
@pytest.mark.parametrize(
    ("call", "want"),
    [
        ({}, "cktile"),
        ({"gate_up_interleave": None}, "cktile"),
        ({"swiglu_limit": 0.0}, "cktile"),
        ({"is_ep": True}, "cktile"),
        ({"token": 16}, "flydsl"),
        ({"inter_dim": 384}, "flydsl"),
        ({"swiglu_limit": 7.0}, "flydsl"),
        ({"gate_mode": GateMode.SEPARATED, "gate_up_interleave": False}, "flydsl"),
    ],
    ids=[
        "interleaved",
        "untagged",
        "no-clamp",
        "ep",
        "past-split-k",
        "inter-dim-384",
        "clamp",
        "separated",
    ],
)
def test_silu_decode_stays_on_cktile_split_k(monkeypatch, call, want):
    monkeypatch.setattr(fused_moe_module, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(fused_moe_module, "cfg_2stages", ({}, {}))
    decode = {
        "token": 1,
        "model_dim": 2048,
        "inter_dim": 768,
        "activation": ActivationType.Silu,
        "gate_mode": GateMode.INTERLEAVE,
        "gate_up_interleave": True,
    }
    try:
        meta = _dispatch(**{**decode, **call})
    finally:
        get_2stage_cfgs.cache_clear()
    assert _stage_backend(meta.stage1) == _stage_backend(meta.stage2) == want
    assert (meta.ksplit > 1) == (want == "cktile")


@_SKIP
@pytest.mark.parametrize(
    ("call", "error", "message"),
    [
        (
            {"bias1": torch.zeros((4, 512))},
            NotImplementedError,
            "SiLU is not supported: per-expert bias",
        ),
        ({"expert_mask": torch.ones(4, dtype=torch.int32)}, _Stage, None),
    ],
    ids=["bias-rejected", "ep-reaches-dispatch"],
)
def test_silu_a16w4_entry_check(monkeypatch, call, error, message):
    def dispatched(*args, **kwargs):
        raise _Stage

    monkeypatch.setattr(fused_moe_module, "get_gfx_runtime", lambda: "gfx950")
    # _a16w4_flydsl_route reads the arch through its own module.
    monkeypatch.setattr(flydsl_segment, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(fused_moe_module, "get_2stage_cfgs", dispatched)
    hidden, w1, w2, weights, ids = _a16w4_call_tensors(tokens=4)
    with pytest.raises(error, match=message):
        fused_moe_module._fused_moe_impl(
            hidden,
            w1,
            w2,
            weights,
            ids,
            activation=ActivationType.Silu.value,
            quant_type=QuantType.per_1x32.value,
            quant_dtype_a=dtypes.bf16,
            dtype=dtypes.bf16,
            **call,
        )


@pytest.mark.parametrize(
    ("args", "want"),
    [
        (("silu", "interleave", "fp4"), "guinterleave"),
        (("silu_clamped", "interleave", "fp4"), "guinterleave"),
        (("silu", "separated", "fp4"), "standard"),
        (("silu", "interleave", "int4"), "standard"),
        (("silu", "interleave", "bf16"), "standard"),
        (("situv2", "interleave", "fp4"), "standard"),
        (("swiglu", "interleave", "fp4"), "standard"),
    ],
)
def test_a16wmix_reads_interleaved_w1_for_silu_fp4_only(args, want):
    assert a16wmix_w_layout(*args) == want


@_SKIP
@pytest.mark.parametrize(
    "kernel_name2",
    ["cktile_test", "swiglu_mxfp4_bf16_cktile"],
)
def test_unsafe_tuned_cktile_stage2_is_discarded(monkeypatch, kernel_name2):
    cfg = {
        "block_m": 32,
        "ksplit": 2,
        "kernelName1": "flydsl_test",
        "kernelName2": kernel_name2,
        "run_1stage": False,
    }
    monkeypatch.setattr(fused_moe_module, "cfg_2stages", ({_tuned_key(): cfg}, {}))
    warnings = []
    monkeypatch.setattr(
        fused_moe_module.logger,
        "warning",
        lambda message: warnings.append(str(message)),
    )
    get_2stage_cfgs.cache_clear()
    try:
        meta = _dispatch()
    finally:
        get_2stage_cfgs.cache_clear()

    assert any("discarding unsafe CK-Tile MXFP4 stage2 config" in w for w in warnings)
    assert _stage_backend(meta.stage2) == "flydsl"


# The tuned A16W4 key omits expert bias and gate/up layout.
A16W4_INTER = 1536
A16W4_ROW = {
    "block_m": 16,
    "ksplit": 0,
    "kernelName1": "flydsl_moe1_abf16_wfp4_bf16_t16x64x256_w2_xcd1_kw2",
    "kernelName2": "flydsl_moe2_abf16_wfp4_bf16_t16x256x256_atomic_bnt2",
    "run_1stage": False,
}
A4W4_ROW = {
    "block_m": 32,
    "ksplit": 0,
    "kernelName1": "flydsl_moe1_afp4_wfp4_bf16_t32x32x256_bnt0_xcd4_kw4_fp4",
    "kernelName2": "flydsl_moe2_layout_afp4_wfp4_bf16_t32x128x256_atomic_sbm32",
    "run_1stage": False,
}
# A tuned a4w4 prefill row (M=8192) with a layout stage 2 that checks the sort block.
A4W4_M8192_ROW = {
    "block_m": 64,
    "ksplit": 0,
    "kernelName1": "flydsl_moe1_afp4_wfp4_bf16_t64x128x256_w4_bnt0_fp4",
    "kernelName2": "flydsl_moe2_layout_afp4_wfp4_bf16_t64x256x256_reduce_sbm64",
    "run_1stage": False,
}


_FP4_STAGE1 = "flydsl_moe1_afp4_wfp4_bf16_t32x32x256_kw2_fp4"
_FP8_STAGE1 = "flydsl_moe1_afp8_wfp4_bf16_t32x128x256_w4_gui_fp8"
_OPUS_GS384_STAGE1 = "opus_moe1_afp8_wfp4_bf16_t32x384_gs_qgb6_stream_fp8"


@_SKIP
@pytest.mark.parametrize(
    ("q_dtype_a", "inter_dim", "kernel_name1", "kernel_name2", "pad", "stage1_pad"),
    [
        # Stage 2s that read every column: stage 1 must write them all.
        (
            dtypes.fp4x2,
            INTER_DIM,
            _FP4_STAGE1,
            "flydsl_moe2_layout_afp4_wfp4_bf16_t32x128x128_atomic_nt_sbm32",
            64,
            0,
        ),
        (
            dtypes.fp4x2,
            INTER_DIM,
            _FP4_STAGE1,
            (
                "moe_ck2stages_gemm2_64x32x32x128_1x1_MulABScaleExpertWeightShuffled"
                "_v1_Nswizzle0_Quant3_MulRoutedWeight1_FP4X2_FP4X2_B16"
            ),
            64,
            0,
        ),
        (
            dtypes.fp8,
            INTER_DIM,
            "opus_moe1_afp8_wfp4_bf16_t32x384_pair_kw7_m3_fp8",
            "flydsl_moe2_layout_afp8_wfp4_bf16_t32x128x128_atomic_nt_sbm32",
            64,
            0,
        ),
        # CK-Tile's a8w4 pipeline takes no k_pad_zeros: it reads every column, with
        # an even (512) or odd (768) number of 256-column K loops.
        (dtypes.fp8, 512, _FP8_STAGE1, "cktile_a8w4_bm32", 192, 0),
        (dtypes.fp8, 768, _FP8_STAGE1, "cktile_a8w4_bm32", 192, 0),
        # The v1 FlyDSL stage 2 skips whole 128-column blocks, at most its tile_k.
        (
            dtypes.fp4x2,
            INTER_DIM,
            _FP4_STAGE1,
            "flydsl_moe2_afp4_wfp4_bf16_t32x128x128_atomic",
            64,
            0,
        ),
        (
            dtypes.fp4x2,
            INTER_DIM,
            _FP4_STAGE1,
            "flydsl_moe2_afp4_wfp4_bf16_t32x128x128_atomic",
            256,
            128,
        ),
        # A tile_k of 256 runs as 128 unless 256 divides inter_dim.
        (
            dtypes.fp4x2,
            384,
            _FP4_STAGE1,
            "flydsl_moe2_afp4_wfp4_bf16_t32x128x256_atomic",
            256,
            128,
        ),
        (
            dtypes.fp4x2,
            768,
            _FP4_STAGE1,
            "flydsl_moe2_afp4_wfp4_bf16_t32x128x256_atomic",
            384,
            256,
        ),
        # The Opus stage 2 reads only the unpadded width; it runs on gfx950 only.
        pytest.param(
            dtypes.fp8,
            INTER_DIM,
            _FP8_STAGE1,
            "opus_moe2_afp8_wfp4_atomic_t32x128x256_sbm32_occ1_cache_b2_ws2",
            64,
            64,
            marks=pytest.mark.skipif(
                fused_moe_module.get_gfx_runtime() != "gfx950",
                reason="the Opus stage 2 runs only on gfx950",
            ),
        ),
        # An Opus stage 1 before CK-Tile gets 0 too.
        (dtypes.fp8, 768, _OPUS_GS384_STAGE1, "cktile_a8w4_bm32", 192, 0),
        # An Opus stage 1 writes whole tiles: 192 columns for t*x384_gs, so not
        # 768 - 128 = 640 but all 768; 128 for t*x256_gs, so 640.
        (
            dtypes.fp8,
            768,
            _OPUS_GS384_STAGE1,
            "flydsl_moe2_afp8_wfp4_bf16_t32x128x128_atomic",
            192,
            0,
        ),
        (
            dtypes.fp8,
            768,
            "opus_moe1_afp8_wfp4_bf16_t32x256_gs_qgb4_fp8",
            "flydsl_moe2_afp8_wfp4_bf16_t32x128x128_atomic",
            192,
            128,
        ),
    ],
)
def test_padded_stage1_writes_the_columns_stage2_reads(
    monkeypatch, q_dtype_a, inter_dim, kernel_name1, kernel_name2, pad, stage1_pad
):
    key = _tuned_key(inter_dim, ActivationType.Silu, q_dtype_a)
    cfg = {
        "block_m": 32,
        "ksplit": 0,
        "kernelName1": kernel_name1,
        "kernelName2": kernel_name2,
        "run_1stage": False,
    }
    monkeypatch.setattr(fused_moe_module, "cfg_2stages", ({key: cfg}, {}))
    get_2stage_cfgs.cache_clear()
    try:
        meta = get_2stage_cfgs(
            TOKEN,
            MODEL_DIM,
            inter_dim,
            E,
            TOPK,
            dtypes.bf16,
            q_dtype_a,
            dtypes.fp4x2,
            QuantType.per_1x32,
            True,
            ActivationType.Silu,
            False,
            0,
            pad,
            is_shuffled=True,
            # The fp8 stage 1s here read gate and up interleaved only.
            gate_mode=(
                GateMode.INTERLEAVE if q_dtype_a == dtypes.fp8 else GateMode.SEPARATED
            ),
            opus_weights_shuffled=True,
        )
    finally:
        get_2stage_cfgs.cache_clear()

    assert meta.stage1.keywords["kernelName"] == kernel_name1
    assert meta.stage1.keywords["inter_dim_pad"] == stage1_pad


_V1_FP4_ROW = {
    "block_m": 32,
    "ksplit": 0,
    "kernelName1": _FP4_STAGE1,
    "kernelName2": "flydsl_moe2_afp4_wfp4_bf16_t32x128x128_atomic",
    "run_1stage": False,
}


@_SKIP
@pytest.mark.parametrize(
    ("inter_dim", "q_dtype_a", "row", "has_stage2_bias", "stage1_pad"),
    [
        # The bf16-activation v1 FlyDSL stage 2 (a16w-mix) reads every column.
        (A16W4_INTER, dtypes.bf16, A16W4_ROW, False, 0),
        # The v1 FlyDSL stage 2 skips whole 128-column blocks, unless it has a bias.
        (INTER_DIM, dtypes.fp4x2, _V1_FP4_ROW, False, 128),
        (INTER_DIM, dtypes.fp4x2, _V1_FP4_ROW, True, 0),
    ],
    ids=["a16w4", "v1", "v1-stage2-bias"],
)
def test_padded_swiglu_stage1_writes_the_columns_stage2_reads(
    monkeypatch, inter_dim, q_dtype_a, row, has_stage2_bias, stage1_pad
):
    """Swiglu rows with pad 256: stage 1 leaves unwritten only what stage 2 skips."""
    monkeypatch.setattr(
        fused_moe_module,
        "cfg_2stages",
        ({_tuned_key(inter_dim, q_dtype_a=q_dtype_a): row}, {}),
    )
    get_2stage_cfgs.cache_clear()
    try:
        meta = get_2stage_cfgs(
            TOKEN,
            MODEL_DIM,
            inter_dim,
            E,
            TOPK,
            dtypes.bf16,
            q_dtype_a,
            dtypes.fp4x2,
            QuantType.per_1x32,
            True,
            ActivationType.Swiglu,
            False,
            0,
            256,
            is_shuffled=True,
            has_stage2_bias=has_stage2_bias,
            opus_weights_shuffled=True,
        )
    finally:
        get_2stage_cfgs.cache_clear()

    assert meta.stage1.keywords["kernelName"] == row["kernelName1"]
    assert meta.stage2.keywords["kernelName"] == row["kernelName2"]
    assert meta.stage1.keywords["inter_dim_pad"] == stage1_pad


def _collect_warnings(monkeypatch):
    warnings = []
    monkeypatch.setattr(
        fused_moe_module.logger,
        "warning",
        lambda message: warnings.append(str(message)),
    )
    return warnings


def _flydsl_discards(warnings, family="a16w4"):
    return [w for w in warnings if f"discarding {family} FlyDSL tuned config" in w]


def _a16w4_call_tensors(tokens=TOKEN, experts=4, topk=2, model_dim=256, inter_dim=256):
    """Uninitialized CPU inputs of a small a16w4 MoE call: bf16 activations and
    preshuffled fp4x2 weights, enough to reach the tuned-row lookup."""
    w1 = torch.empty((experts, 2 * inter_dim, model_dim // 2), dtype=dtypes.fp4x2)
    w2 = torch.empty((experts, model_dim, inter_dim // 2), dtype=dtypes.fp4x2)
    w1.is_shuffled = w2.is_shuffled = True
    return (
        torch.empty((tokens, model_dim), dtype=dtypes.bf16),
        w1,
        w2,
        torch.ones((tokens, topk), dtype=torch.float32),
        torch.zeros((tokens, topk), dtype=torch.int32),
    )


def _dispatch_tuned(
    monkeypatch,
    row,
    *,
    activation=ActivationType.Swiglu,
    q_dtype_a=dtypes.bf16,
    q_dtype_w=dtypes.fp4x2,
    token=TOKEN,
    family="a16w4",
    **call,
):
    key = _tuned_key(
        A16W4_INTER, activation, q_dtype_a, token=token, q_dtype_w=q_dtype_w
    )
    rows = {key: row} if row is not None else {}
    monkeypatch.setattr(fused_moe_module, "cfg_2stages", (rows, {}))
    warnings = _collect_warnings(monkeypatch)
    try:
        meta = _dispatch(
            inter_dim=A16W4_INTER,
            activation=activation,
            q_dtype_a=q_dtype_a,
            q_dtype_w=q_dtype_w,
            token=token,
            **call,
        )
    finally:
        get_2stage_cfgs.cache_clear()
    return meta, _flydsl_discards(warnings, family)


@_SKIP
@pytest.mark.parametrize("block_size_M", [None, 16], ids=["no-override", "same-size"])
def test_a16w4_flydsl_tuned_row_is_kept_for_plain_calls(monkeypatch, block_size_M):
    meta, discarded = _dispatch_tuned(monkeypatch, A16W4_ROW, block_size_M=block_size_M)
    assert not discarded
    assert (_stage_backend(meta.stage1), _stage_backend(meta.stage2)) == (
        "flydsl",
        "flydsl",
    )
    assert meta.block_m == A16W4_ROW["block_m"]


# Only gfx950 SiLU calls keep A in bf16, so only they may run an abf16 row.
@_SKIP
@pytest.mark.parametrize(("gfx", "n_discards"), [("gfx950", 0), ("gfx942", 1)])
def test_a16w4_flydsl_tuned_row_serves_silu_on_gfx950(monkeypatch, gfx, n_discards):
    monkeypatch.setattr(fused_moe_module, "get_gfx_runtime", lambda: gfx)
    meta, discarded = _dispatch_tuned(
        monkeypatch, A16W4_ROW, activation=ActivationType.Silu
    )
    assert len(discarded) == n_discards
    stage1_kn = getattr(meta.stage1, "keywords", {}).get("kernelName", "")
    assert (stage1_kn == A16W4_ROW["kernelName1"]) == (n_discards == 0)
    if n_discards:
        assert "SiLU on gfx950" in discarded[0]


@_SKIP
def test_a16w4_swiglu_bias_dispatch(monkeypatch):
    meta, _ = _dispatch_tuned(
        monkeypatch, A16W4_ROW, has_stage1_bias=True, has_stage2_bias=True
    )
    backend = "flydsl" if fused_moe_module.get_gfx_runtime() == "gfx950" else "cktile"
    assert _stage_backend(meta.stage1) == _stage_backend(meta.stage2) == backend


@_SKIP
@pytest.mark.parametrize(
    ("call", "want_bias", "want_backend"),
    [
        (
            {"gate_mode": GateMode.INTERLEAVE, "gate_up_interleave": True},
            (False, False),
            ("cktile", "cktile"),
        ),
        ({"gate_mode": GateMode.INTERLEAVE}, (False, False), ("cktile", "cktile")),
        ({"gate_up_interleave": True}, (False, False), ("cktile", "cktile")),
        (
            {"has_stage1_bias": True, "block_size_M": 32},
            (True, False),
            ("cktile", "cktile"),
        ),
        # Only SwiGLU forwards a bias. Stage 1 reads separated weights.
        # Each keeps the default route it had without a row (the SiTUv2
        # default is FlyDSL with default block_m and no bias in the metadata;
        # the kernel-name assertion distinguishes the discard from a kept row).
        (
            {"activation": ActivationType.Situv2, "has_stage1_bias": True},
            (False, False),
            ("flydsl", "flydsl"),
        ),
        (
            {"activation": ActivationType.Silu, "gate_up_interleave": True},
            (False, False),
            ("ck_moe_stage1", "ck_moe_stage2_fwd"),
        ),
    ],
    ids=[
        "interleave",
        "interleave-mode-only",
        "interleave-tag-only",
        "bias1-and-override",
        "situv2-bias1",
        "silu-interleave",
    ],
)
def test_a16w4_flydsl_tuned_row_is_discarded_for_bias_or_interleave(
    monkeypatch, call, want_bias, want_backend
):
    meta, discarded = _dispatch_tuned(monkeypatch, A16W4_ROW, **call)
    assert len(discarded) == 1
    assert (_stage_backend(meta.stage1), _stage_backend(meta.stage2)) == want_backend
    stage1_kn = getattr(meta.stage1, "keywords", {}).get("kernelName", "")
    assert stage1_kn != A16W4_ROW["kernelName1"]
    assert (meta.has_bias, meta.stage2_has_bias) == want_bias


@_SKIP
@pytest.mark.parametrize(
    ("row", "activation", "q_dtype_a", "call"),
    [
        (A4W4_ROW, ActivationType.Swiglu, dtypes.fp4x2, {"has_stage1_bias": True}),
    ],
    ids=[
        "swiglu-a4w4-bias",
    ],
)
def test_flydsl_tuned_row_outside_guarded_a16w4_prefix_is_kept(
    monkeypatch, row, activation, q_dtype_a, call
):
    meta, discarded = _dispatch_tuned(
        monkeypatch, row, activation=activation, q_dtype_a=q_dtype_a, **call
    )
    assert not discarded
    assert meta.block_m == row["block_m"]
    assert _stage_backend(meta.stage1) == "flydsl"


# A caller's block_size_M sizes moe_sorting and both gemms, but the row key does not
# carry it: the a16w4 FlyDSL stage 1 would run 16-row tiles on a 32-row layout.
@_SKIP
@pytest.mark.parametrize(
    ("activation", "want_backend"),
    [
        (ActivationType.Swiglu, ("cktile", "cktile")),
        (ActivationType.Situv2, ("flydsl", "flydsl")),
    ],
    ids=["swiglu", "situv2"],
)
def test_a16w4_flydsl_tuned_row_is_discarded_for_other_block_size(
    monkeypatch, activation, want_backend
):
    meta, discarded = _dispatch_tuned(
        monkeypatch, A16W4_ROW, activation=activation, block_size_M=32
    )
    assert len(discarded) == 1 and "block_size_M=32" in discarded[0]
    assert (_stage_backend(meta.stage1), _stage_backend(meta.stage2)) == want_backend


def _route(meta):
    stages = (meta.stage1, meta.stage2)
    kernels = [getattr(s, "keywords", {}).get("kernelName") for s in stages]
    return [_stage_backend(s) for s in stages], kernels, meta.block_m


def _row(block_m, kernel1, kernel2):
    return {
        "block_m": block_m,
        "ksplit": 0,
        "kernelName1": kernel1,
        "kernelName2": kernel2,
        "run_1stage": False,
    }


_FP8_INTERLEAVED = {
    "q_dtype_a": dtypes.fp8,
    "gate_mode": GateMode.INTERLEAVE,
    "gate_up_interleave": True,
}
# The same for the other FlyDSL stage-1 families (their stage 1 checks nothing; a FlyDSL
# stage 2 raises, an Opus stage 2 runs with the row's sort block): shipped rows, the
# call that reads them, and the untuned tile an M=8192 call sorts with without the row.
# An override equal to that tile runs as it did before the row.
_SORT_BOUND = {
    "a4w4": (A4W4_M8192_ROW, {"q_dtype_a": dtypes.fp4x2}, 128),
    "a8w4": (
        _row(
            64,
            "flydsl_moe1_afp8_wfp4_bf16_t64x256x256_w3_gui_fp8",
            "flydsl_moe2_afp8_wfp4_bf16_t64x256x256_atomic_bnt2_persist",
        ),
        _FP8_INTERLEAVED,
        128,
    ),
    "a8w4-opus": (
        _row(
            32,
            "flydsl_moe1_afp8_wfp4_bf16_t32x128x256_w3_gui_fp8",
            "opus_moe2_afp8_wfp4_atomic_t32x128x256_sbm32_occ1_cache_b3_ws2",
        ),
        _FP8_INTERLEAVED,
        128,
    ),
    "a16wi4": (
        _row(
            64,
            "flydsl_moe1_abf16_wint4_bf16_t64x128x128_bnt0",
            "flydsl_moe2_abf16_wint4_bf16_t64x128x128_atomic",
        ),
        {"q_dtype_a": dtypes.bf16, "q_dtype_w": dtypes.i4x2},
        32,
    ),
    "mxfp8": (
        _row(
            64,
            "flydsl_moe1_afp8_wfp8_bf16_t64x128x256_w4_bnt0_gui",
            "flydsl_moe2_layout_afp8_wfp8_bf16_t64x256x256_reduce_sbm64",
        ),
        {**_FP8_INTERLEAVED, "q_dtype_w": dtypes.fp8},
        128,
    ),
}
# Per family: no override, the row's block_m, the untuned tile, and one fitting neither.
_SORT_BOUND_CASES = [
    (name, block_size_M)
    for name, (row, _, tile) in _SORT_BOUND.items()
    for block_size_M in (
        None,
        row["block_m"],
        tile,
        next(b for b in (32, 64, 128) if b not in (row["block_m"], tile)),
    )
]


@_SKIP
@pytest.mark.skipif(
    fused_moe_module.get_gfx_runtime() != "gfx950",
    reason="these per_1x32 FlyDSL kernels run only on gfx950",
)
@pytest.mark.parametrize(
    ("name", "block_size_M"),
    _SORT_BOUND_CASES,
    ids=[f"{name}-{block_size_M}" for name, block_size_M in _SORT_BOUND_CASES],
)
def test_flydsl_tuned_row_is_discarded_for_other_block_size(
    monkeypatch, name, block_size_M
):
    row, call, tile = _SORT_BOUND[name]
    family = name.split("-")[0]
    call = {
        **call,
        "activation": ActivationType.Silu,
        "token": 8192,
        "block_size_M": block_size_M,
        "family": family,
    }
    meta, discarded = _dispatch_tuned(monkeypatch, row, **call)
    if block_size_M in (None, row["block_m"]):
        assert not discarded
        assert _route(meta)[1:] == (
            [row["kernelName1"], row["kernelName2"]],
            row["block_m"],
        )
    else:
        assert discarded == [
            (
                f"[fused_moe] discarding {family} FlyDSL tuned config: block_size_M="
                f"{block_size_M} differs from the row's block_m={row['block_m']}; "
                "using default heuristics"
            )
        ]
        no_row, _ = _dispatch_tuned(monkeypatch, None, **call)
        assert _route(meta) == _route(no_row)
        assert meta.block_m == tile


class _Lookup(Exception):
    pass


# The override must reach the row lookup: fused_moe sorts with it right after.
@_SKIP
@pytest.mark.parametrize(
    ("block_size_M", "want"), [(-1, None), (16, 16), (32, 32)], ids=["none", "16", "32"]
)
def test_fused_moe_impl_passes_block_size_to_the_row_lookup(
    monkeypatch, block_size_M, want
):
    seen = []

    def spy(*args, **kwargs):
        seen.append(kwargs.get("block_size_M", "not passed"))
        raise _Lookup

    monkeypatch.setattr(fused_moe_module, "get_2stage_cfgs", spy)
    hidden, w1, w2, weights, ids = _a16w4_call_tensors(tokens=4)
    with pytest.raises(_Lookup):
        fused_moe_module._fused_moe_impl(
            hidden,
            w1,
            w2,
            weights,
            ids,
            activation=ActivationType.Swiglu.value,
            quant_type=QuantType.per_1x32.value,
            block_size_M=block_size_M,
            dtype=dtypes.bf16,
        )
    assert seen == [want]


# fused_moe_2stages takes the sorted inputs and their block size from the caller, so
# its own lookup must see that size, with no fused_moe and no metadata transform.
@_SKIP
@pytest.mark.parametrize(
    ("block_size_M", "want", "n_discards"),
    [(32, "cktile", 1), (16, "flydsl", 0)],
    ids=["32", "16"],
)
def test_fused_moe_2stages_selects_by_block_size(
    monkeypatch, block_size_M, want, n_discards
):
    experts, topk, model_dim, inter_dim = 4, 2, 256, 256
    key = _tuned_key(
        inter_dim,
        model_dim=model_dim,
        experts=experts,
        topk=topk,
    )
    monkeypatch.setattr(fused_moe_module, "cfg_2stages", ({key: A16W4_ROW}, {}))
    warnings = _collect_warnings(monkeypatch)
    seen = []

    def lookup(*args, **kwargs):
        meta = get_2stage_cfgs(*args, **kwargs)
        seen.append((_stage_backend(meta.stage1), _stage_backend(meta.stage2)))
        raise _Lookup

    monkeypatch.setattr(fused_moe_module, "get_2stage_cfgs", lookup)
    get_2stage_cfgs.cache_clear()
    hidden, w1, w2, weights, ids = _a16w4_call_tensors(
        experts=experts, topk=topk, model_dim=model_dim, inter_dim=inter_dim
    )
    try:
        # `ids` stands in for the sorted inputs: the lookup raises before they are read.
        with pytest.raises(_Lookup):
            fused_moe_module.fused_moe_2stages(
                hidden,
                w1,
                w2,
                topk,
                ids,
                weights,
                ids,
                ids,
                torch.empty_like(hidden),
                True,
                block_size_M,
                activation=ActivationType.Swiglu,
                quant_type=QuantType.per_1x32,
                q_dtype_a=dtypes.bf16,
                q_dtype_w=dtypes.fp4x2,
            )
    finally:
        get_2stage_cfgs.cache_clear()
    assert seen == [(want, want)]
    assert len(_flydsl_discards(warnings)) == n_discards


@_SKIP
def test_cktile_stage2_rejects_unsafe_mxfp4_shape(monkeypatch):
    monkeypatch.setattr(
        aiter,
        "moe_cktile2stages_gemm2",
        lambda *args, **kwargs: pytest.fail("unsafe CK-Tile kernel was called"),
    )
    a2 = SimpleNamespace(shape=(TOKEN, TOPK, INTER_DIM // 2))
    w1 = SimpleNamespace(shape=(E, INTER_DIM * 2, MODEL_DIM // 2))
    w2 = SimpleNamespace(
        dtype=dtypes.fp4x2,
        shape=(E, MODEL_DIM, INTER_DIM // 2),
    )

    with pytest.raises(NotImplementedError, match="inter_dim.*multiple of 256"):
        cktile_moe_stage2(
            a2,
            w1,
            w2,
            None,
            None,
            None,
            None,
            TOPK,
            None,
            None,
            32,
        )


@_SKIP
def test_cktile_stage2_allows_aligned_mxfp4_shape(monkeypatch):
    called = []
    monkeypatch.setattr(
        aiter,
        "moe_cktile2stages_gemm2",
        lambda *args, **kwargs: called.append(True),
    )
    a2 = SimpleNamespace(shape=(TOKEN, TOPK, 128))
    w1 = SimpleNamespace(shape=(E, 512, MODEL_DIM // 2))
    w2 = SimpleNamespace(dtype=dtypes.fp4x2, shape=(E, MODEL_DIM, 128))

    cktile_moe_stage2(
        a2,
        w1,
        w2,
        None,
        None,
        None,
        None,
        TOPK,
        None,
        None,
        32,
    )
    assert called == [True]


def _undo_shuffle_scale(scale):
    sm, sn = scale.shape
    return (
        scale.view(sm // 32, sn // 8, 4, 16, 2, 2)
        .permute(0, 5, 3, 1, 4, 2)
        .contiguous()
        .view(sm, sn)
    )


@pytest.mark.parametrize(
    ("dtype", "src_value", "pad_value"),
    [
        (torch.uint8, 0x22, 0x7F),
        (torch.bfloat16, 2.0, 1.0),
    ],
)
def test_shuffle_scale_standard_layout_initializes_padding(dtype, src_value, pad_value):
    src = torch.tensor([[src_value]], dtype=dtype)
    padded = _undo_shuffle_scale(shuffle_scale(src))

    assert padded[0, 0].item() == src_value
    padded[0, 0] = pad_value
    assert torch.all(padded == pad_value)


def _load_fallback_tables(monkeypatch, csv_name):
    """Load primary/fallback dicts from one model CSV via the merged-config path.

    AITER_CONFIGS.get_config_file() is LRU-cached with the env var read inside
    the body (aiter/jit/core.py), so an AITER_CONFIG_FMOE env override is
    ignored once another test resolved the path first. Replace the module's
    AITER_CONFIGS with a stub pointing at the target CSV instead.
    """
    import os
    import types

    tune_file = os.path.join(
        os.path.dirname(aiter.__file__), "configs", "model_configs", csv_name
    )
    if not os.path.exists(tune_file):
        pytest.skip(f"{tune_file} not found")

    monkeypatch.setattr(
        fused_moe_module,
        "AITER_CONFIGS",
        types.SimpleNamespace(AITER_CONFIG_FMOE_FILE=tune_file),
    )
    monkeypatch.setattr(fused_moe_module, "cfg_2stages", None)
    get_2stage_cfgs.cache_clear()

    try:
        # Trigger global config loading with config_file=None
        get_2stage_cfgs(
            16,
            6144,
            1536,
            129,
            5,
            dtypes.bf16,
            dtypes.bf16,
            dtypes.fp4x2,
            QuantType.per_1x32,
            True,
            ActivationType.Swiglu,
            False,
            0,
            0,
            config_file=None,
        )
    finally:
        get_2stage_cfgs.cache_clear()

    assert fused_moe_module.cfg_2stages is not None
    return fused_moe_module.cfg_2stages


def _fallback_rows_with_kn1_prefix(fallback, *prefixes):
    return [
        (k, cfg.get("kernelName1"), cfg.get("kernelName2"))
        for k, cfg in fallback.items()
        if isinstance(cfg.get("kernelName1"), str)
        and cfg["kernelName1"].startswith(prefixes)
    ]


# _flydsl_stage1_wrapper parses tile parameters from the kernel name and compiles
# with the caller's activation, so tuned FlyDSL rows can serve cross-activation
# fallback matches — but only for activations whose operand preparation matches
# the row's A dtype. For abf16 rows that is Swiglu, SiTUv2 and, on gfx950, SiLU
# (the bf16 passthrough preps); other activations are discarded by
# get_2stage_cfgs. A supported caller can still violate the sorting layout
# (block_size_M vs the row's block_m).
@_SKIP
@pytest.mark.parametrize(
    ("block_size_M", "want_discards"),
    [(16, 0), (32, 1)],
    ids=["matching-block", "mismatched-block"],
)
def test_fallback_cross_activation_match_validates_block_size(
    monkeypatch, block_size_M, want_discards
):
    # The tuned CSV only has gfx950/cu_num=256 rows; pin the runtime to match.
    monkeypatch.setattr(fused_moe_module, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(fused_moe_module, "get_cu_num", lambda: 256)

    _, fallback = _load_fallback_tables(monkeypatch, "minimax_m3_a16w4_tuned_fmoe.csv")
    assert _fallback_rows_with_kn1_prefix(
        fallback, "flydsl_moe1_abf16_wfp4_"
    ), "expected FlyDSL a16w4 rows in the activation-disabled fallback map"

    # A SiTUv2 call at the tuned Swiglu key (token=16, H=6144, I=1536, E=129,
    # topk=5, block_m=16) matches only through the fallback map.
    meta, discarded = _fallback_lookup(
        monkeypatch, 16, ActivationType.Situv2, block_size_M=block_size_M
    )
    assert len(discarded) == want_discards, f"discards: {discarded}"
    if want_discards:
        assert "block_size_M=32" in discarded[0]
    else:
        assert (_stage_backend(meta.stage1), _stage_backend(meta.stage2)) == (
            "flydsl",
            "flydsl",
        )
        assert meta.block_m == 16


def _fallback_lookup(monkeypatch, token, activation, **kwargs):
    """Look up the tuned a16w4 key for `token` after the tables are loaded."""
    warnings = _collect_warnings(monkeypatch)
    get_2stage_cfgs.cache_clear()
    try:
        meta = get_2stage_cfgs(
            token,
            6144,
            1536,
            129,
            5,
            dtypes.bf16,
            dtypes.bf16,
            dtypes.fp4x2,
            QuantType.per_1x32,
            True,
            activation,
            False,
            0,
            0,
            is_shuffled=True,
            opus_weights_shuffled=True,
            **kwargs,
        )
    finally:
        get_2stage_cfgs.cache_clear()
    return meta, _flydsl_discards(warnings)


# The a16w4 stage 1 launches tuned rows with the standard layout for every
# activation, so a cross-activation fallback match must be rejected when the
# caller's weights are interleaved -- and kept when the layout matches. A gfx950
# SiLU caller keeps the row too: its operand preparation keeps A in bf16, as for
# SiTUv2 and re-routed Swiglu.
@_SKIP
@pytest.mark.parametrize(
    ("activation", "call", "want_discards", "want_msg"),
    [
        (ActivationType.Situv2, {}, 0, None),
        (
            ActivationType.Situv2,
            {"gate_up_interleave": True, "gate_mode": GateMode.INTERLEAVE},
            1,
            "bias or interleaved",
        ),
        (ActivationType.Silu, {}, 0, None),
        (
            ActivationType.Silu,
            {"gate_up_interleave": True, "gate_mode": GateMode.INTERLEAVE},
            1,
            "bias or interleaved",
        ),
    ],
    ids=[
        "situv2-plain-kept",
        "situv2-interleave-discarded",
        "silu-plain-kept",
        "silu-interleave-discarded",
    ],
)
def test_fallback_cross_activation_match_validates_layout(
    monkeypatch, activation, call, want_discards, want_msg
):
    monkeypatch.setattr(fused_moe_module, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(fused_moe_module, "get_cu_num", lambda: 256)
    _load_fallback_tables(monkeypatch, "minimax_m3_a16w4_tuned_fmoe.csv")

    # A call at the tuned Swiglu token-1 key (H=6144, I=1536, E=129, topk=5)
    # with a different activation matches only through the fallback map.
    meta, discarded = _fallback_lookup(monkeypatch, 1, activation, **call)
    assert len(discarded) == want_discards, f"discards: {discarded}"
    if want_discards:
        assert want_msg in discarded[0]
    else:
        assert (_stage_backend(meta.stage1), _stage_backend(meta.stage2)) == (
            "flydsl",
            "flydsl",
        )
        assert meta.block_m == 16


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
