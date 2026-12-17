# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""W4A6 MoE: MXFP4 (E2M1) weights x MXFP6 (E2M3) activations through ``fused_moe``.

``fused_moe(..., quant_dtype_a=dtypes.fp6)`` runs the FlyDSL MXMOE kernels of the
``flydsl_mxmoe_g1_a6w4_*`` / ``flydsl_moe2_layout_afp6_wfp4_*`` rows of
``minimax_m3_a6w4_tuned_fmoe.csv`` (MiniMax-M3.1 MoE: hidden 6144, 129 experts,
top-5, SwiGLU; inter 384 and 768). Both the GEMM1 input and the SwiGLU
intermediate are quantized to MXFP6 with one E8M0 scale per 32 values.

The kernel output is compared with aiter's torch MoE reference
(``torch_moe_stage1`` / ``torch_moe_stage2``) fed with MXFP6 activations: the input
and the SwiGLU intermediate are rounded onto the E2M3 grid with the kernels' scale
rule, 2^ceil(log2(amax / 7.5)), round-to-nearest-even. The error against
unquantized activations is printed next to it as the cost of the format.

Run:
    pytest op_tests/test_flydsl_moe_a6w4.py -q
    python op_tests/test_flydsl_moe_a6w4.py
"""

import functools

import pytest
import torch

from aiter import ActivationType, QuantType, dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime

E, HIDDEN, TOPK = 129, 6144, 5
INTERS = (384, 768)
# 16384 reaches the BN384 GEMM1 rows at inter 384.
TOKENS = (1, 3, 8, 64, 300, 1024, 4096, 16384)
FP6_MAX = 7.5
# Kernel vs same-numerics reference measures 0.002-0.003; leaving out one MXFP6
# rounding stage moves the output by about 0.03.
TOL = 0.01

_GFX950 = pytest.mark.skipif(
    not (torch.cuda.is_available() and get_gfx_runtime() == "gfx950"),
    reason="gfx950 required",
)


def mx_quant_fp6(x):
    """x [..., K] -> fp32 E2M3 values times their per-32 E8M0 scale."""
    from aiter.ops.gemm_op_a6w6 import _e2m3_table
    from aiter.utility import fp4_utils

    xb = x.float().reshape(*x.shape[:-1], -1, 32)
    scale = fp4_utils.e8m0_to_f32(
        fp4_utils._f32_to_e8m0_ceil_impl(xb.abs().amax(-1, keepdim=True) / FP6_MAX)
    )
    codes = fp4_utils._f32_to_floatx_unpacked(xb / scale, 2, 3)
    levels = torch.from_numpy(_e2m3_table()).to(x.device)
    return (levels[codes.long()] * scale).reshape(x.shape)


@functools.cache
def _weights(inter, experts=E, seed=0):
    """MXFP4 weights (random N(0, 1/100)): the shuffled tensors ``fused_moe`` takes
    (W4A8/W4A6 layout, gate/up interleaved in stage 1) and the plain ones aiter's
    torch reference takes."""
    import aiter
    from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

    g = torch.Generator(device="cuda").manual_seed(seed)
    quant = aiter.get_torch_quant(QuantType.per_1x32)

    def mx(rows, cols):
        w = torch.randn((experts, rows, cols), generator=g, device="cuda") / 10
        wq, ws = quant(w.to(dtypes.bf16), quant_dtype=dtypes.fp4x2)
        return wq.view(experts, rows, cols // 2), ws

    w1q, w1s = mx(2 * inter, HIDDEN)
    w2q, w2s = mx(HIDDEN, inter)
    w1 = shuffle_weight_a16w4(w1q, 16, True)
    w2 = shuffle_weight_a16w4(w2q, 16, False)
    w1.is_shuffled = w2.is_shuffled = True
    kernel = (
        w1,
        w2,
        shuffle_scale_a16w4(w1s, experts, True),
        shuffle_scale_a16w4(w2s, experts, False),
    )
    return kernel, (w1q, w2q, w1s, w2s)


def run_torch(x, topk_weight, topk_ids, ref_weights, quant_act):
    """aiter's torch MoE reference over the MXFP4 weights. With ``quant_act`` the
    input and the SwiGLU intermediate are MXFP6-quantized first, as in the kernels."""
    from aiter.fused_moe import torch_moe_stage1, torch_moe_stage2

    w1q, w2q, w1s, w2s = ref_weights
    a1 = mx_quant_fp6(x) if quant_act else x.float()
    h = torch_moe_stage1(
        a1,
        w1q,
        w2q,
        topk_weight,
        topk_ids,
        dtype=dtypes.fp32,
        activation=ActivationType.Swiglu,
        quant_type=QuantType.per_1x32,
        w1_scale=w1s,
    )
    if quant_act:
        h = mx_quant_fp6(h)
    return torch_moe_stage2(
        h,
        w1q,
        w2q,
        topk_weight,
        topk_ids,
        dtype=dtypes.fp32,
        quant_type=QuantType.per_1x32,
        w2_scale=w2s,
    )


def _inputs(tokens, topk=TOPK, experts=E, seed=None):
    from aiter.fused_moe import fused_topk

    g = torch.Generator(device="cuda").manual_seed(tokens if seed is None else seed)
    x = torch.randn((tokens, HIDDEN), generator=g, device="cuda").to(dtypes.bf16)
    score = torch.randn((tokens, experts), generator=g, device="cuda").to(dtypes.bf16)
    topk_weight, topk_ids = fused_topk(x, score, topk, True)
    return x, topk_weight, topk_ids


def _fused_moe_a6w4(x, kernel_weights, topk_weight, topk_ids, **overrides):
    from aiter.fused_moe import fused_moe

    w1, w2, w1_scale, w2_scale = kernel_weights
    kwargs = {
        "w1_scale": w1_scale,
        "w2_scale": w2_scale,
        "quant_type": QuantType.per_1x32,
        "activation": ActivationType.Swiglu,
        "doweight_stage1": False,
        "gate_mode": "interleave",
        "quant_dtype_a": dtypes.fp6,
    }
    kwargs.update(overrides)
    out = fused_moe(x, w1, w2, topk_weight, topk_ids, **kwargs)
    torch.cuda.synchronize()
    return out


def _rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


def _check(out, x, topk_weight, topk_ids, ref_weights, label):
    assert torch.isfinite(out.float()).all()
    args = (x, topk_weight, topk_ids, ref_weights)
    err = _rel(out, run_torch(*args, quant_act=True))
    ideal = _rel(out, run_torch(*args, quant_act=False))
    print(
        f"{label}: kernel vs same-numerics ref {err:.4f}, vs unquantized-A {ideal:.4f}"
    )
    assert err < TOL


def test_a6w4_kernel_names_parse():
    from aiter.ops.flydsl.mxfp4_kname import (
        _parse_mxfp4_g1_kname,
        parse_flydsl_v2_gemm2_kernel,
    )

    p1 = _parse_mxfp4_g1_kname("flydsl_mxmoe_g1_a6w4_128x256x256_fp6out_swiglu_xcd2")
    assert (p1["a_dtype"], p1["out_dtype"], p1["BM"]) == ("fp6", "fp6", 128)
    p2 = parse_flydsl_v2_gemm2_kernel(
        "flydsl_moe2_layout_afp6_wfp4_bf16_t128x256x128_scatter_sbm128"
    )
    assert (p2["a_dtype"], p2["b_dtype"]) == ("fp6", "fp4")
    p8 = _parse_mxfp4_g1_kname("flydsl_mxmoe_g1_a8w4_128x256x256_fp8out_swiglu")
    assert (p8["a_dtype"], p8["out_dtype"]) == ("fp8", "fp8")


@pytest.mark.parametrize(
    "name",
    [
        "flydsl_mxmoe_g1_a6w4_128x256x256_swiglu",  # fp6 input, fp4 intermediate
        "flydsl_mxmoe_g1_a8w4_128x256x256_fp6out_swiglu",  # fp6 only with a6w4
        "flydsl_mxmoe_g1_a6w4_128x256x256_fp6out_fp8out_swiglu",
    ],
)
def test_a6w4_kernel_names_reject_mixed_formats(name):
    from aiter.ops.flydsl.mxfp4_kname import _parse_mxfp4_g1_kname

    with pytest.raises(ValueError):
        _parse_mxfp4_g1_kname(name)


def test_a6w4_rows_use_distinct_activation_dtype():
    """The W4A6 rows must not share a lookup key with W4A8 rows."""
    import csv
    import os

    import aiter

    path = os.path.join(
        os.path.dirname(os.path.dirname(aiter.__file__)),
        "aiter/configs/model_configs/minimax_m3_a6w4_tuned_fmoe.csv",
    )
    if not os.path.exists(path):
        path = os.path.join(
            os.path.dirname(aiter.__file__),
            "configs/model_configs/minimax_m3_a6w4_tuned_fmoe.csv",
        )
    with open(path) as f:
        rows = list(csv.DictReader(f))
    assert {(int(r["inter_dim"]), int(r["token"])) for r in rows} >= {
        (i, t) for i in INTERS for t in (1, 4096)
    }
    for r in rows:
        assert r["q_dtype_a"] == str(dtypes.fp6)
        assert "_a6w4_" in r["kernelName1"] and "_afp6_wfp4_" in r["kernelName2"]


@_GFX950
@pytest.mark.parametrize("inter", INTERS)
@pytest.mark.parametrize("tokens", TOKENS)
def test_fused_moe_a6w4_matches_same_numerics_reference(inter, tokens):
    kernel_weights, ref_weights = _weights(inter)
    x, topk_weight, topk_ids = _inputs(tokens)
    out = _fused_moe_a6w4(x, kernel_weights, topk_weight, topk_ids)
    _check(out, x, topk_weight, topk_ids, ref_weights, f"inter={inter} T={tokens}")


@_GFX950
@pytest.mark.parametrize("tokens", (1, 16, 300, 4096))
def test_fused_moe_a6w4_untuned_shape_uses_default_kernels(tokens):
    """No tuned row (128 experts, top-4): the default a6w4 kernels must be correct."""
    kernel_weights, ref_weights = _weights(768, experts=128)
    x, topk_weight, topk_ids = _inputs(tokens, topk=4, experts=128)
    out = _fused_moe_a6w4(x, kernel_weights, topk_weight, topk_ids)
    _check(out, x, topk_weight, topk_ids, ref_weights, f"untuned E128 top-4 T={tokens}")


@_GFX950
@pytest.mark.parametrize("tokens", (8, 1024))
def test_fused_moe_a6w4_zero_blocks(tokens):
    """All-zero 32-value blocks and an all-zero token (E8M0 scale of a zero block),
    through the inline quantization (8 tokens) and the input quantizer (1024)."""
    kernel_weights, ref_weights = _weights(768)
    x, topk_weight, topk_ids = _inputs(tokens)
    x[:, 32:96] = 0
    x[0] = 0
    out = _fused_moe_a6w4(x, kernel_weights, topk_weight, topk_ids)
    _check(out, x, topk_weight, topk_ids, ref_weights, f"zero blocks T={tokens}")


@_GFX950
@pytest.mark.parametrize(
    "overrides",
    [
        {"activation": ActivationType.Silu},
        {"gate_mode": "separated"},
        {"dtype": dtypes.fp16},
    ],
    ids=["silu", "separated", "fp16"],
)
def test_fused_moe_a6w4_rejects_untested_configurations(overrides):
    kernel_weights, _ = _weights(384)
    x, topk_weight, topk_ids = _inputs(8)
    overrides = dict(overrides)
    if overrides.pop("dtype", None) is not None:
        x = x.to(dtypes.fp16)
    with pytest.raises(NotImplementedError):
        _fused_moe_a6w4(x, kernel_weights, topk_weight, topk_ids, **overrides)


@_GFX950
def test_fused_moe_a6w4_rejects_unsupported_shape():
    """129 experts with top-4 is not a shape the MXFP4 MoE kernels support."""
    kernel_weights, _ = _weights(768)
    x, topk_weight, topk_ids = _inputs(8, topk=4)
    with pytest.raises(NotImplementedError):
        _fused_moe_a6w4(x, kernel_weights, topk_weight, topk_ids)


@_GFX950
def test_fused_moe_a6w4_untuned_shape_honours_mxmoe_fallback_switch(monkeypatch):
    """AITER_MXMOE_FALLBACK=0 turns off the default kernels of a shape with no
    tuned row, as it does for the W4A4 MXMOE fallback."""
    from aiter.fused_moe import get_2stage_cfgs

    kernel_weights, _ = _weights(768, experts=128)
    x, topk_weight, topk_ids = _inputs(5, topk=4, experts=128)
    monkeypatch.setenv("AITER_MXMOE_FALLBACK", "0")
    get_2stage_cfgs.cache_clear()
    try:
        with pytest.raises(NotImplementedError):
            _fused_moe_a6w4(x, kernel_weights, topk_weight, topk_ids)
    finally:
        get_2stage_cfgs.cache_clear()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-s"]))
