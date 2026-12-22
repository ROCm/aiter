# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Dispatch-only coverage for non-256-aligned MXFP4 MoE shapes."""

import functools
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import aiter
import aiter.fused_moe as fused_moe_module
from aiter import ActivationType, QuantType, dtypes
from aiter.fused_moe import cktile_moe_stage2, get_2stage_cfgs
from aiter.jit.utils.chip_info import get_gfx
from aiter.ops.flydsl.moe_common import GateMode
from aiter.ops.shuffle import shuffle_scale

_SKIP = pytest.mark.skipif(
    get_gfx() not in ("gfx942", "gfx950"),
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


def _dispatch(
    *,
    model_dim=MODEL_DIM,
    inter_dim=INTER_DIM,
    gate_mode=GateMode.SEPARATED,
    q_dtype_a=dtypes.bf16,
    both_weights_shuffled=True,
    dtype=dtypes.bf16,
):
    get_2stage_cfgs.cache_clear()
    return get_2stage_cfgs(
        TOKEN,
        model_dim,
        inter_dim,
        E,
        TOPK,
        dtype,
        q_dtype_a,
        dtypes.fp4x2,
        QuantType.per_1x32,
        True,
        ActivationType.Swiglu,
        False,
        0,
        0,
        is_shuffled=True,
        gate_mode=gate_mode,
        opus_weights_shuffled=both_weights_shuffled,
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


@_SKIP
@pytest.mark.parametrize(
    "rows,flag,preference",
    [
        (128, "AITER_MOE_PREFILL_V2_128", "prefer_prefill_v2_128"),
        (1024, "AITER_MOE_PREFILL_BM64", "prefer_prefill_bm64"),
        (16384, "AITER_MOE_PREFILL_16K", "prefer_prefill_16k"),
    ],
)
def test_prefill_runtime_defaults(monkeypatch, rows, flag, preference):
    """Check the exact-row preference passed to the shared tuning bucket."""
    fm = fused_moe_module
    lookup = Mock(side_effect=StopIteration)
    monkeypatch.setattr(fm, "get_2stage_cfgs", lookup)
    monkeypatch.delenv(flag, raising=False)
    with torch.device("meta"):
        w1 = torch.empty(385, 1280, 2560, dtype=dtypes.fp4x2)
        w2 = torch.empty(385, 5120, 320, dtype=dtypes.fp4x2)
        w1.is_shuffled = w2.is_shuffled = True
        w1.gate_up_interleave = True
        for m, value, expected in (
            (rows - 1, None, False),
            (rows, None, True),
            (rows, "0", False),
            (rows, "1", True),
        ):
            if value is not None:
                monkeypatch.setenv(flag, value)
            with pytest.raises(StopIteration):
                fm._fused_moe_impl(
                    torch.empty(m, 5120, dtype=dtypes.bf16),
                    w1,
                    w2,
                    torch.empty(m, 7, dtype=torch.float32),
                    torch.empty(m, 7, dtype=torch.int32),
                    quant_type=QuantType.per_1x32.value,
                    quant_dtype_a=dtypes.fp8,
                    gate_mode=GateMode.INTERLEAVE.value,
                    intermediate_pad=64,
                )
            assert lookup.call_args.args[0] == rows
            assert lookup.call_args.kwargs[preference] is expected


def _clear_prefill_env(monkeypatch):
    for key in (
        "AITER_MOE_SKIP_INTER_PAD",
        "AITER_FLYDSL_STAGE2_FP8",
        "AITER_DEVB_S1FP8_EXACT",
        "AITER_DEVB_S1FP8_EXACT_KEYS",
        "AITER_MXFP4_INTERMEDIATE",
    ):
        monkeypatch.delenv(key, raising=False)


def test_prefill_precision_defaults_are_scoped(monkeypatch):
    from aiter.ops.flydsl.moe_common import (
        _flydsl_stage2_fp8_enabled,
        use_exact_fp8_epilogue,
    )

    _clear_prefill_env(monkeypatch)
    assert not _flydsl_stage2_fp8_enabled()
    assert _flydsl_stage2_fp8_enabled(prefill=True)
    for tile in ((32, 3, 4), (64, 3, 1)):
        assert not use_exact_fp8_epilogue(*tile)
        assert use_exact_fp8_epilogue(*tile, prefill=True)
    monkeypatch.setenv("AITER_MXFP4_INTERMEDIATE", "1")
    assert not _flydsl_stage2_fp8_enabled(prefill=True)
    monkeypatch.setenv("AITER_FLYDSL_STAGE2_FP8", "0")
    monkeypatch.setenv("AITER_DEVB_S1FP8_EXACT", "0")
    assert not _flydsl_stage2_fp8_enabled(prefill=True)
    assert not use_exact_fp8_epilogue(32, 3, 4, prefill=True)


@_SKIP
@pytest.mark.parametrize("rows", [128, 1024])
@pytest.mark.parametrize(
    "overrides,exact_keys,custom,expected,allow_v2",
    [
        ({}, None, False, 64, True),
        ({}, None, "different", 32, False),
        ({}, "32/3/4,64/3/1", False, 64, True),
        ({}, "", False, 64, False),
        ({}, "32/3/4", False, 32, True),
        ({}, "64/3/1", False, 32, False),
        # A merged table with the stock pair is eligible; a different pair is not.
        ({}, "32/3/4,64/3/1", "merged", 64, True),
        ({}, "32/3/4,64/3/1", "different", 32, False),
        ({"intermediate_pad": 0}, "32/3/4,64/3/1", False, 32, False),
        ({"is_ep": True}, "32/3/4,64/3/1", False, 32, False),
        ({"has_num_local_tokens": True}, "32/3/4,64/3/1", False, 32, False),
        ({"has_activation_scales": True}, "32/3/4,64/3/1", False, 32, False),
        ({"has_stage2_scatter": True}, "32/3/4,64/3/1", False, 32, False),
        ({"gate_up_interleave": False}, "32/3/4,64/3/1", False, 32, False),
        ({"opus_weights_shuffled": False}, "32/3/4,64/3/1", False, 32, False),
        ({"q_dtype_a2": dtypes.bf16}, "32/3/4,64/3/1", False, 64, False),
    ],
)
def test_a8w4_prefill_tile_pair(
    monkeypatch, rows, overrides, exact_keys, custom, expected, allow_v2
):
    fm = fused_moe_module
    monkeypatch.setattr(fm, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(fm, "get_cu_num", lambda: 256)
    monkeypatch.setattr(fm, "_MOE_A8W4_BYPASS_QUANT", False)
    _clear_prefill_env(monkeypatch)
    if exact_keys is not None:
        monkeypatch.setenv("AITER_MOE_SKIP_INTER_PAD", "1")
        monkeypatch.setenv("AITER_FLYDSL_STAGE2_FP8", "1")
        monkeypatch.setenv("AITER_DEVB_S1FP8_EXACT", "1")
        monkeypatch.setenv("AITER_DEVB_S1FP8_EXACT_KEYS", exact_keys)
    monkeypatch.delenv("AITER_CONFIG_FMOE", raising=False)
    if custom:
        monkeypatch.setenv("AITER_CONFIG_FMOE", "custom.csv")
    monkeypatch.setattr(type(fm.AITER_CONFIGS), "AITER_CONFIG_FMOE_FILE", "stub.csv")
    shape = (rows, 5120, 640, 385, 7)
    key = (
        "gfx950",
        256,
        *shape,
        str(ActivationType.Silu),
        str(dtypes.bf16),
        str(dtypes.fp8),
        str(dtypes.fp4x2),
        str(QuantType.per_1x32),
        True,
        False,
    )
    row = {
        "block_m": 32,
        "ksplit": 0,
        "kernelName1": "flydsl_moe1_afp8_wfp4_bf16_t32x128x256_w3_bnt0_gui_xcd4",
        "kernelName2": "flydsl_moe2_layout_afp8_wfp4_bf16_t32x256x128_reduce",
    }
    if rows == 128:
        row["kernelName1"] = "flydsl_moe1_afp8_wfp4_bf16_t32x128x256_w3_gui_xcd4"
        row["kernelName2"] = "flydsl_moe2_afp8_wfp4_bf16_t32x256x128_atomic_bnt2"
    if custom == "different":
        row["kernelName1"] = row["kernelName1"].replace("_w3_", "_w2_")
    original = row.copy()
    monkeypatch.setattr(fm, "cfg_2stages", ({key: row}, {}))
    kwargs = dict(
        input_dtype=dtypes.bf16,
        intermediate_pad=64,
        gate_mode=GateMode.INTERLEAVE,
        opus_weights_shuffled=True,
    )
    kwargs.update(overrides)
    get_2stage_cfgs.cache_clear()
    try:
        # The overrides must not mutate a shared tuning row or its cached fallback.
        for prefer, use_ab, bm in [
            (False, False, 32),
            (True, False, expected),
            (True, True, expected),
            (False, True, 32),
            (True, False, expected),
        ]:
            meta = get_2stage_cfgs(
                *shape,
                dtypes.bf16,
                dtypes.fp8,
                dtypes.fp4x2,
                QuantType.per_1x32,
                True,
                ActivationType.Silu,
                False,
                0,
                prefer_prefill_bm64=prefer and rows == 1024,
                prefer_prefill_lds_ab=use_ab,
                prefer_prefill_v2_128=prefer and rows == 128,
                **kwargs,
            )
            assert row == original
            selected = (prefer and allow_v2) if rows == 128 else bm == 64
            assert meta.stage1.keywords["prefill_fp8"] is selected
            assert meta.stage2.keywords.get("prefill_fp8", False) is selected
            if rows == 128:
                # Only the BM32 key is required, since the tile never changes.
                fused = prefer and allow_v2
                assert meta.block_m == 32
                assert not meta.stage1.keywords["skip_m_tail"]
                assert meta.skip_inter_quant is fused
                assert meta.stage1.keywords["stage2_skips_inter_pad"] is fused
                assert meta.stage2.keywords.get("weighted_fp8_s8", False) is fused
                if fused:
                    assert meta.fuse_quant == meta.stage1.keywords["out_dtype"] == "fp8"
                    assert meta.stage2.func is fm._flydsl_v2_stage2_wrapper
                else:
                    assert meta.stage2.keywords["kernelName"] == original["kernelName2"]
                continue
            assert meta.block_m == bm
            ab_selected = use_ab and bm == 64
            assert meta.stage1.keywords["skip_m_tail"] is (bm == 64 and not use_ab)
            name = meta.stage1.keywords["kernelName"]
            if ab_selected:
                assert "_t64x256x128_" in name and name.endswith("_xcd1_ldsab")
            elif bm == 32:
                assert name == original["kernelName1"]
            else:
                assert "_t64x128x256_" in name and name.endswith("_xcd1")
            assert f"_t{bm}x256x128_" in meta.stage2.keywords["kernelName"]
    finally:
        get_2stage_cfgs.cache_clear()


@_SKIP
@pytest.mark.parametrize(
    "enabled,exact,tuned",
    [
        (None, True, False),
        (False, True, False),
        (True, False, False),
        (True, True, False),
        (True, True, True),
    ],
)
def test_prefill_16k_untuned_only(monkeypatch, enabled, exact, tuned):
    fm = fused_moe_module
    monkeypatch.setattr(fm, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(fm, "get_cu_num", lambda: 256)
    monkeypatch.setattr(fm, "_MOE_A8W4_BYPASS_QUANT", False)
    _clear_prefill_env(monkeypatch)
    if enabled is None:
        monkeypatch.delenv("AITER_MOE_PREFILL_16K", raising=False)
        enabled = True
    else:
        monkeypatch.setenv("AITER_MOE_PREFILL_16K", str(int(enabled)))
        monkeypatch.setenv("AITER_MOE_SKIP_INTER_PAD", "1")
        monkeypatch.setenv("AITER_FLYDSL_STAGE2_FP8", "1")
        monkeypatch.setenv("AITER_DEVB_S1FP8_EXACT", "1")
        monkeypatch.setenv("AITER_DEVB_S1FP8_EXACT_KEYS", "64/3/1" if exact else "")
    monkeypatch.setattr(type(fm.AITER_CONFIGS), "AITER_CONFIG_FMOE_FILE", "stub.csv")
    shape = (16384, 5120, 640, 385, 7)
    key = (
        "gfx950",
        256,
        *shape,
        str(ActivationType.Silu),
        str(dtypes.bf16),
        str(dtypes.fp8),
        str(dtypes.fp4x2),
        str(QuantType.per_1x32),
        True,
        False,
    )
    existing = {
        "block_m": 32,
        "ksplit": 0,
        "kernelName1": "flydsl_moe1_afp8_wfp4_bf16_t32x128x256_w3_gui_xcd4",
        "kernelName2": "flydsl_moe2_layout_afp8_wfp4_bf16_t32x256x128_reduce",
    }
    monkeypatch.setattr(fm, "cfg_2stages", ({key: existing} if tuned else {}, {}))
    for m in (8193, 16383, 16385, 32768):
        assert not fm.supports_a8w4_intermediate_pad(m, 5120, 640, 576, 385, 7)
    assert fm.supports_a8w4_intermediate_pad(16384, 5120, 640, 576, 385, 7) is enabled
    get_2stage_cfgs.cache_clear()
    try:
        for request in (False, True, False):
            meta = get_2stage_cfgs(
                *shape,
                dtypes.bf16,
                dtypes.fp8,
                dtypes.fp4x2,
                QuantType.per_1x32,
                True,
                ActivationType.Silu,
                False,
                0,
                64,
                gate_mode=GateMode.INTERLEAVE,
                input_dtype=dtypes.bf16,
                opus_weights_shuffled=True,
                prefer_prefill_16k=request,
            )
            selected = request and enabled and exact and not tuned
            assert meta.stage1.keywords.get("prefill_fp8", False) is selected
            assert meta.stage2.keywords.get("prefill_fp8", False) is selected
            assert meta.stage1.keywords.get("skip_m_tail", False) is selected
            assert meta.stage2.keywords.get("weighted_fp8_s8", False) is selected
            if selected:
                assert meta.block_m == 64 and meta.skip_inter_quant
                assert meta.stage1.keywords["kernelName"] == fm.PREFILL_S1_BM64
            if tuned:
                assert meta.stage2.keywords["kernelName"] == existing["kernelName2"]
    finally:
        get_2stage_cfgs.cache_clear()


@_SKIP
@pytest.mark.parametrize("bm", [32, 64])
def test_prefill_partial_m_compile_key(monkeypatch, bm):
    pytest.importorskip("flydsl")
    from aiter.ops.flydsl import moe_kernels
    from aiter.ops.flydsl.kernels import mixed_moe_gemm_2stage

    monkeypatch.setattr(mixed_moe_gemm_2stage, "compile_mixed_moe_gemm1", dict)
    monkeypatch.setenv("AITER_MOE_PREFILL_S1_B_PF", "4,3")
    compile_s1 = functools.partial(
        moe_kernels.compile_flydsl_moe_stage1,
        5120,
        640,
        385,
        7,
        bm,
        128,
        256,
        False,
        "fp8",
        "fp4",
        "fp8",
    )
    key = "AITER_MOE_PREFILL_S1_PARTIAL_M"
    monkeypatch.delenv(key, raising=False)
    for value in (None, "1", "0", "1"):
        if value is not None:
            monkeypatch.setenv(key, value)
        cfg = compile_s1(skip_m_tail=True)
        assert cfg["skip_m_tail"] is (bm == 64 and value != "0")
        assert cfg["prefill_bm64"] is (bm == 64)
        assert cfg["b_prefetch"] == ((4, 3) if bm == 64 else (2, 2))
        assert not compile_s1(skip_m_tail=False)["skip_m_tail"]
    if bm == 64:
        monkeypatch.setenv(key, "invalid")
        with pytest.raises(ValueError, match=key):
            compile_s1(skip_m_tail=True)


@_SKIP
@pytest.mark.parametrize(
    "kernel_name2",
    ["cktile_test", "swiglu_mxfp4_bf16_cktile"],
)
def test_unsafe_tuned_cktile_stage2_is_discarded(monkeypatch, kernel_name2):
    key = (
        fused_moe_module.get_gfx_runtime(),
        fused_moe_module.get_cu_num(),
        TOKEN,
        MODEL_DIM,
        INTER_DIM,
        E,
        TOPK,
        str(ActivationType.Swiglu),
        str(dtypes.bf16),
        str(dtypes.bf16),
        str(dtypes.fp4x2),
        str(QuantType.per_1x32),
        True,
        False,
    )
    cfg = {
        "block_m": 32,
        "ksplit": 2,
        "kernelName1": "flydsl_test",
        "kernelName2": kernel_name2,
        "run_1stage": False,
    }
    monkeypatch.setattr(fused_moe_module, "cfg_2stages", ({key: cfg}, {}))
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
