# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Dispatch-only coverage for non-256-aligned MXFP4 MoE shapes."""

import functools
from types import SimpleNamespace

import pytest
import torch

import aiter
import aiter.fused_moe as fused_moe_module
from aiter import ActivationType, QuantType, dtypes
from aiter.fused_moe import cktile_moe_stage2, get_2stage_cfgs
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.moe_common import GateMode
from aiter.ops.shuffle import shuffle_scale

_SKIP = pytest.mark.skipif(
    get_gfx_runtime() not in ("gfx942", "gfx950"),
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
    token=TOKEN,
    model_dim=MODEL_DIM,
    experts=E,
    topk=TOPK,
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
        str(dtypes.fp4x2),
        str(QuantType.per_1x32),
        True,
        False,
    )


def _dispatch(
    *,
    token=TOKEN,
    model_dim=MODEL_DIM,
    inter_dim=INTER_DIM,
    expert=E,
    topk=TOPK,
    gate_mode=GateMode.SEPARATED,
    q_dtype_a=dtypes.bf16,
    both_weights_shuffled=True,
    dtype=dtypes.bf16,
    activation=ActivationType.Swiglu,
    use_g1u1=True,
    doweight_stage1=False,
    has_stage1_bias=False,
    has_stage2_bias=False,
    gate_up_interleave=None,
    block_size_M=None,
    **extra_kwargs,
):
    get_2stage_cfgs.cache_clear()
    return get_2stage_cfgs(
        token,
        model_dim,
        inter_dim,
        expert,
        topk,
        dtype,
        q_dtype_a,
        dtypes.fp4x2,
        QuantType.per_1x32,
        use_g1u1,
        activation,
        doweight_stage1,
        0,
        0,
        is_shuffled=True,
        gate_mode=gate_mode,
        has_stage1_bias=has_stage1_bias,
        has_stage2_bias=has_stage2_bias,
        gate_up_interleave=gate_up_interleave,
        opus_weights_shuffled=both_weights_shuffled,
        block_size_M=block_size_M,
        **extra_kwargs,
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
    if get_gfx_runtime() == "gfx942":
        if inter_dim % 128 != 0:
            with pytest.raises(NotImplementedError, match="inter_dim"):
                _dispatch(inter_dim=inter_dim)
            return
        want = "flydsl"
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
    if get_gfx_runtime() == "gfx942":
        with pytest.raises(NotImplementedError):
            _dispatch(**kwargs)
        return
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
    if get_gfx_runtime() == "gfx942" and (
        q_dtype_a != dtypes.bf16 or gate_mode != GateMode.SEPARATED
    ):
        with pytest.raises(NotImplementedError):
            _dispatch(q_dtype_a=q_dtype_a, gate_mode=gate_mode)
        return
    meta = _dispatch(q_dtype_a=q_dtype_a, gate_mode=gate_mode)
    assert _stage_backend(meta.stage2) == want


@_SKIP
def test_mxfp4_swiglu_fp16_output_does_not_use_a16w4():
    if get_gfx_runtime() == "gfx942":
        with pytest.raises(NotImplementedError, match="dtype"):
            _dispatch(dtype=dtypes.fp16)
        return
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
    if get_gfx_runtime() == "gfx942":
        with pytest.raises(NotImplementedError, match="preshuffled"):
            _dispatch(both_weights_shuffled=False)
        return
    meta = _dispatch(both_weights_shuffled=False)
    assert _stage_backend(meta.stage2) == "cktile"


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


# Tuned FlyDSL a16w4 rows: the a16w4 port ignores per-expert bias and reads W1 in the
# standard gate/up layout, and neither is part of the row key.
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


def _collect_warnings(monkeypatch):
    warnings = []
    monkeypatch.setattr(
        fused_moe_module.logger,
        "warning",
        lambda message: warnings.append(str(message)),
    )
    return warnings


def _a16w4_discards(warnings):
    return [w for w in warnings if "discarding a16w4 FlyDSL tuned config" in w]


def _a16w4_call_tensors(
    tokens=TOKEN, experts=4, topk=2, model_dim=256, inter_dim=256, device="cpu"
):
    """Uninitialized inputs of a small a16w4 MoE call: bf16 activations and
    preshuffled fp4x2 weights, enough to reach the tuned-row lookup."""
    w1 = torch.empty(
        (experts, 2 * inter_dim, model_dim // 2), dtype=dtypes.fp4x2, device=device
    )
    w2 = torch.empty(
        (experts, model_dim, inter_dim // 2), dtype=dtypes.fp4x2, device=device
    )
    w1.is_shuffled = w2.is_shuffled = True
    return (
        torch.empty((tokens, model_dim), dtype=dtypes.bf16, device=device),
        w1,
        w2,
        torch.ones((tokens, topk), dtype=torch.float32, device=device),
        torch.zeros((tokens, topk), dtype=torch.int32, device=device),
    )


def _dispatch_tuned(
    monkeypatch,
    row,
    *,
    activation=ActivationType.Swiglu,
    q_dtype_a=dtypes.bf16,
    **call,
):
    key = _tuned_key(A16W4_INTER, activation, q_dtype_a)
    monkeypatch.setattr(fused_moe_module, "cfg_2stages", ({key: row}, {}))
    warnings = _collect_warnings(monkeypatch)
    try:
        meta = _dispatch(
            inter_dim=A16W4_INTER, activation=activation, q_dtype_a=q_dtype_a, **call
        )
    finally:
        get_2stage_cfgs.cache_clear()
    return meta, _a16w4_discards(warnings)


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


@_SKIP
@pytest.mark.parametrize(
    ("call", "want_bias", "want_backend"),
    [
        ({"has_stage1_bias": True}, (True, False), ("cktile", "cktile")),
        ({"has_stage2_bias": True}, (False, True), ("cktile", "cktile")),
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
        # The a16w4 stage 1 launches with w_layout="standard" and no bias
        # argument for every activation, so non-Swiglu callers discard too.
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
        "bias1",
        "bias2",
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
    if get_gfx_runtime() == "gfx942":
        with pytest.raises(NotImplementedError):
            _dispatch_tuned(monkeypatch, A16W4_ROW, **call)
        return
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
        (A4W4_ROW, ActivationType.Swiglu, dtypes.fp4x2, {"block_size_M": 16}),
    ],
    ids=[
        "swiglu-a4w4-bias",
        "swiglu-a4w4-block",
    ],
)
def test_flydsl_tuned_row_outside_guarded_a16w4_prefix_is_kept(
    monkeypatch, row, activation, q_dtype_a, call
):
    if get_gfx_runtime() == "gfx942":
        with pytest.raises(NotImplementedError):
            _dispatch_tuned(
                monkeypatch, row, activation=activation, q_dtype_a=q_dtype_a, **call
            )
        return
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
    if get_gfx_runtime() == "gfx942":
        want_backend = ("flydsl", "flydsl")
    meta, discarded = _dispatch_tuned(
        monkeypatch, A16W4_ROW, activation=activation, block_size_M=32
    )
    assert len(discarded) == 1 and "block_size_M=32" in discarded[0]
    assert (_stage_backend(meta.stage1), _stage_backend(meta.stage2)) == want_backend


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
    if get_gfx_runtime() == "gfx942":
        want = "flydsl"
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
    assert len(_a16w4_discards(warnings)) == n_discards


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
# the row's A dtype. For abf16 rows that is Swiglu and SiTUv2 (the two bf16
# passthrough preps); other activations are discarded by get_2stage_cfgs. A
# supported caller can still violate the sorting layout (block_size_M vs the
# row's block_m).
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
    return meta, _a16w4_discards(warnings)


# The a16w4 stage 1 launches with w_layout="standard" and no bias argument for
# every activation, so a cross-activation fallback match must be rejected when
# the caller's weights are interleaved -- and kept when the layout matches.
# A SiLU caller is rejected outright: the a16w4 operand preparation keeps A in
# bf16 only for SiTUv2 and re-routed Swiglu, so a SiLU match would hand packed
# fp4x2 A + e8m0 scales to the bf16 stage-1 wrapper.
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
        (ActivationType.Silu, {}, 1, "supports only Swiglu and SiTUv2"),
    ],
    ids=["situv2-plain-kept", "situv2-interleave-discarded", "silu-plain-discarded"],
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


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"has_stage1_bias": True}, "per-expert bias"),
        ({"is_ep": True}, "expert-parallel"),
        ({"has_stage2_scatter": True}, "stage2_scatter"),
        ({"q_dtype_a2": dtypes.fp8}, "intermediate quant dtype"),
        (
            {
                "input_dtype": dtypes.fp8,
                "has_activation_scales": True,
                "_has_input_activation_scales": True,
            },
            "input_dtype",
        ),
        (
            {"has_activation_scales": True, "_has_input_activation_scales": True},
            "activation scales",
        ),
        ({"inter_dim": 192}, "inter_dim"),
        ({"model_dim": 384}, "model_dim"),
        ({"activation": ActivationType.Gelu}, "activation"),
        ({"activation": ActivationType.Relu2, "use_g1u1": False}, "use_g1u1|Relu2"),
        ({"gate_mode": GateMode.INTERLEAVE}, "gate_mode"),
        ({"dtype": dtypes.fp16}, "dtype"),
        ({"doweight_stage1": True}, "doweight_stage1"),
        ({"both_weights_shuffled": False}, "preshuffled"),
    ],
)
def test_gfx942_mxfp4_a16w4_guard_rejects_unsupported_inputs(
    monkeypatch, overrides, match
):
    monkeypatch.setattr(fused_moe_module, "get_gfx_runtime", lambda: "gfx942")
    kw = {"model_dim": 256, "inter_dim": 128, "expert": 8, "topk": 2, **overrides}
    try:
        with pytest.raises(NotImplementedError, match=match):
            _dispatch(**kw)
    finally:
        get_2stage_cfgs.cache_clear()


def test_gfx942_tuned_rows_validated_and_a8w4_preserved(monkeypatch):
    """Validate gfx942 tuned a16w4, mixed CK2stages discard, and tuned a8w4 rows."""
    monkeypatch.setattr(fused_moe_module, "get_gfx_runtime", lambda: "gfx942")
    monkeypatch.setattr(fused_moe_module, "get_cu_num", lambda: 304)
    a16_kn1 = "flydsl_moe1_abf16_wfp4_bf16_t32x128x128"
    a16_kn2 = "flydsl_moe2_abf16_wfp4_bf16_t32x128x256_atomic"
    g942_kn1 = "flydsl_moe1_afp8_wfp4_bf16_t32x64x256_g942_kw2"
    g942_kn2 = "flydsl_moe2_abf16_wfp4_bf16_t32x256x128_atomic"
    asm_kn1 = "_ZN5aiter50fmoe_bf16_pertokenMXfp4Fp8_g1u1_novs_situv2_32x256E"

    def _row(kn1, kn2="", run_1stage=False):
        return {
            "block_m": 32,
            "ksplit": 0,
            "kernelName1": kn1,
            "kernelName2": kn2,
            "run_1stage": run_1stage,
        }

    sk = {"model_dim": 3584, "experts": 896, "topk": 16}
    table = {
        _tuned_key(512, ActivationType.Silu, dtypes.bf16, token=1024, **sk): _row(
            a16_kn1, a16_kn2
        ),
        _tuned_key(512, ActivationType.Silu, dtypes.bf16, token=2048, **sk): _row(
            a16_kn1, "moe_ck2stages_gemm2_test"
        ),
        _tuned_key(512, ActivationType.Situv2, dtypes.fp8, token=128, **sk): _row(
            g942_kn1, g942_kn2
        ),
        _tuned_key(512, ActivationType.Situv2, dtypes.fp8, token=1024, **sk): _row(
            asm_kn1, run_1stage=True
        ),
    }
    monkeypatch.setattr(fused_moe_module, "cfg_2stages", (table, {}))
    warnings = _collect_warnings(monkeypatch)
    shape = {"model_dim": 3584, "inter_dim": 512, "expert": 896, "topk": 16}
    a8_kw = {
        **shape,
        "q_dtype_a": dtypes.fp8,
        "activation": ActivationType.Situv2,
        "situ_beta": 4.0,
        "situ_linear_beta": 25.0,
        "input_dtype": dtypes.fp8,
        "has_activation_scales": True,
        "_has_input_activation_scales": True,
    }
    try:
        with pytest.raises(NotImplementedError, match="per-expert bias"):
            _dispatch(
                token=1024,
                activation=ActivationType.Silu,
                has_stage1_bias=True,
                **shape,
            )
        meta = _dispatch(token=1024, activation=ActivationType.Silu, **shape)
        assert meta.stage1.keywords["kernelName"] == a16_kn1
        assert meta.stage2.keywords["kernelName"] == a16_kn2

        meta_ck = _dispatch(token=2048, activation=ActivationType.Silu, **shape)
        assert any("CK2stages" in w for w in warnings)
        assert _stage_backend(meta_ck.stage2) == "flydsl"

        assert _dispatch(token=128, **a8_kw).stage1.keywords["kernelName"] == g942_kn1
        assert _dispatch(token=1024, **a8_kw).stage1.keywords["kernelName"] == asm_kn1
        with pytest.raises(NotImplementedError):
            _dispatch(token=1024, has_stage1_bias=True, **a8_kw)
    finally:
        get_2stage_cfgs.cache_clear()


@pytest.mark.parametrize(
    ("M", "model_dim", "inter_dim", "topk", "block_size_M", "exc", "match"),
    [
        (16, 256, 128, 2, 32, ValueError, "does not match kernel tile"),
        (262144, 9216, 256, 2, None, NotImplementedError, "input tensor.*0x7FFFFFFF"),
        (
            262144,
            256,
            512,
            16,
            None,
            NotImplementedError,
            "intermediate tensor.*0x7FFFFFFF",
        ),
    ],
)
def test_a16wmix_runtime_guards_before_sorting(
    monkeypatch, M, model_dim, inter_dim, topk, block_size_M, exc, match
):
    monkeypatch.setattr(fused_moe_module, "get_gfx_runtime", lambda: "gfx942")
    monkeypatch.setattr(fused_moe_module, "get_gfx", lambda: "gfx942")
    monkeypatch.setattr(fused_moe_module, "cfg_2stages", ({}, {}))
    monkeypatch.setattr(
        fused_moe_module,
        "moe_sorting",
        lambda *a, **kw: pytest.fail("moe_sorting should not be called"),
    )
    args = _a16w4_call_tensors(M, 4, topk, model_dim, inter_dim, device="meta")
    get_2stage_cfgs.cache_clear()
    try:
        with pytest.raises(exc, match=match):
            fused_moe_module._fused_moe_impl(
                *args,
                activation=ActivationType.Silu,
                quant_type=QuantType.per_1x32,
                block_size_M=block_size_M,
                dtype=dtypes.bf16,
            )
    finally:
        get_2stage_cfgs.cache_clear()


def test_direct_fused_moe_2stages_rejects_mismatched_block_size_m(monkeypatch):
    monkeypatch.setattr(fused_moe_module, "get_gfx_runtime", lambda: "gfx942")
    monkeypatch.setattr(fused_moe_module, "get_gfx", lambda: "gfx942")
    monkeypatch.setattr(fused_moe_module, "cfg_2stages", ({}, {}))
    M, E, topk, model_dim, inter_dim = 32, 4, 2, 256, 256
    hidden, w1, w2, _, _ = _a16w4_call_tensors(
        M, E, topk, model_dim, inter_dim, device="cpu"
    )
    z = torch.zeros(1, dtype=torch.int32)
    moe_out = torch.zeros((M, model_dim), dtype=dtypes.bf16)
    get_2stage_cfgs.cache_clear()
    try:
        with pytest.raises(ValueError, match="does not match kernel tile"):
            fused_moe_module.fused_moe_2stages(
                hidden,
                w1,
                w2,
                topk,
                z,
                torch.zeros(1, dtype=torch.float32),
                z,
                z,
                moe_out,
                True,
                32,
                activation=ActivationType.Silu,
                quant_type=QuantType.per_1x32,
                q_dtype_a=dtypes.bf16,
                q_dtype_w=dtypes.fp4x2,
            )
    finally:
        get_2stage_cfgs.cache_clear()


def test_atomic_bf16_unaligned_output_uses_aligned_scratch(monkeypatch):
    monkeypatch.setattr(fused_moe_module, "get_gfx_runtime", lambda: "gfx942")
    monkeypatch.setattr(fused_moe_module, "get_gfx", lambda: "gfx942")
    monkeypatch.setattr(fused_moe_module, "cfg_2stages", ({}, {}))
    M, model_dim = 4, 256
    args = _a16w4_call_tensors(M, 4, 2, model_dim, 128, device="cpu")
    output = torch.zeros(M * model_dim + 1, dtype=dtypes.bf16)[1:].view(M, model_dim)
    assert output.data_ptr() % 4 != 0
    expected = torch.full((M, model_dim), 3.5, dtype=dtypes.bf16)
    sort_outputs_seen = []

    def fake_moe_sorting(*a, **kw):
        sort_outputs_seen.append(kw.get("output"))
        z = torch.zeros(1, dtype=torch.int32)
        return z, torch.zeros(1), z, z, expected.clone()

    def fake_fused_moe_2stages(*a, **kw):
        assert a[8].data_ptr() % 4 == 0
        return a[8]

    monkeypatch.setattr(fused_moe_module, "moe_sorting", fake_moe_sorting)
    monkeypatch.setattr(fused_moe_module, "fused_moe_2stages", fake_fused_moe_2stages)
    get_2stage_cfgs.cache_clear()
    try:
        ret = fused_moe_module._fused_moe_impl(
            *args,
            activation=ActivationType.Silu,
            quant_type=QuantType.per_1x32,
            dtype=dtypes.bf16,
            output=output,
        )
    finally:
        get_2stage_cfgs.cache_clear()
    assert (
        sort_outputs_seen == [None] and ret is output and torch.equal(output, expected)
    )


def test_a16w4_missing_weight_scales_rejected():
    from aiter.ops.flydsl.moe_kernels import flydsl_moe_stage1, flydsl_moe_stage2

    z = torch.zeros(16, dtype=torch.int32)
    with pytest.raises(ValueError, match="requires w1_scale"):
        flydsl_moe_stage1(
            torch.empty((1, 256), dtype=dtypes.bf16),
            torch.empty((2, 256, 128), dtype=torch.uint8),
            z,
            torch.zeros(1, dtype=torch.int32),
            torch.ones(1, dtype=torch.int32),
            a_dtype="bf16",
            b_dtype="fp4",
        )
    with pytest.raises(ValueError, match="requires w2_scale"):
        flydsl_moe_stage2(
            torch.empty((16, 128), dtype=dtypes.bf16),
            torch.empty((2, 256, 64), dtype=torch.uint8),
            z,
            torch.zeros(1, dtype=torch.int32),
            torch.ones(1, dtype=torch.int32),
            out=torch.empty((1, 256), dtype=dtypes.bf16),
            a_dtype="bf16",
            b_dtype="fp4",
        )


def test_gfx950_fp8_splitk_stage2_quant_bypass_preserved(monkeypatch):
    """gfx950 FP8 A8W4 split-K calls must keep bypassing stage-2 mxfp8 quant."""
    hidden_states, w1, w2, _, _ = _a16w4_call_tensors(4, 4, 2, 256, 256)
    z, moe_out = torch.zeros(16, dtype=torch.int32), torch.zeros_like(hidden_states)
    quant_calls, stage2_a2_scales = [], []

    def fake_mxfp8_quant(inp, *a, **kw):
        quant_calls.append(inp.shape)
        return (
            torch.empty(inp.shape, dtype=dtypes.fp8),
            torch.empty((16, 8), dtype=dtypes.fp8_e8m0),
        )

    meta = fused_moe_module.MOEMetadata(
        functools.partial(lambda *a, **kw: None),
        functools.partial(
            lambda *a, **kw: stage2_a2_scales.append(kw.get("a2_scale")) or moe_out
        ),
        block_m=16,
        ksplit=2,
        run_1stage=False,
    )
    monkeypatch.setattr(fused_moe_module, "get_2stage_cfgs", lambda *a, **kw: meta)
    monkeypatch.setattr(
        fused_moe_module, "fused_dynamic_mxfp8_quant_moe_sort", fake_mxfp8_quant
    )
    fused_moe_module.fused_moe_2stages(
        hidden_states,
        w1,
        w2,
        2,
        z,
        torch.zeros(16, dtype=torch.float32),
        z[:1],
        z[:2],
        moe_out,
        True,
        16,
        activation=ActivationType.Swiglu,
        quant_type=QuantType.per_1x32,
        q_dtype_a=dtypes.fp8,
        q_dtype_w=dtypes.fp4x2,
        _metadata_transform=lambda _: meta,
    )
    assert len(quant_calls) == 1 and stage2_a2_scales == [None]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
