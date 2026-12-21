# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import functools

import pytest
import torch
import torch.nn.functional as F

from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4
from aiter.ops.triton.moe.moe_mxfp4_a8w4_small_m import moe_mxfp4_a8w4_small_m
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.utility.fp4_utils import e8m0_to_f32

pytestmark = pytest.mark.skipif(
    get_arch() != "gfx950",
    reason="moe_mxfp4_a8w4_small_m has pinned configs for gfx950 only",
)

# (experts, hidden size, intermediate size, top-k): DeepSeek-V4-Pro TP8, and another
# shape with other sizes and an odd top-k.
DSV4 = (384, 7168, 384, 6)
OTHER = (32, 2048, 256, 5)
E, H, N, TOP_K = DSV4
LIMIT = 10.0
# Against the reference below, the relative L2 error on gfx950 was at most 2.6e-3 in
# 120 cases (both shapes, 1 and 2 tokens, three routings, five seeds, two clamps): the
# FP32 sums have another order, which moves some MXFP8 roundings.
REL_L2_TOL = 5e-3
_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _codes(experts, rows, cols, generator, low, high):
    """Random E2M1 codes [experts, rows, cols / 2] and E8M0 scales [experts, rows,
    cols / 32]."""
    w = torch.randint(
        0,
        256,
        (experts, rows, cols // 2),
        dtype=torch.uint8,
        device="cuda",
        generator=generator,
    )
    s = torch.randint(
        low,
        high,
        (experts, rows, cols // 32),
        dtype=torch.uint8,
        device="cuda",
        generator=generator,
    )
    return w, s


@functools.cache
def _weights(case="regular", shape=DSV4):
    """Unshuffled weights (w1 rows are [gate; up]) and the layout the op reads.

    "scale_fallback" gives a few blocks of experts 0 and 1 scales outside the range
    that the scaled MFMA takes, so the bf16 path of both schedules runs. "small_w1"
    divides the gate and up weights by 2^66, for inputs that are 2^66 times larger.
    "nan_scale" sets some down scales of expert 0 to 255, the E8M0 NaN. The weights
    that these scales and their activations meet are positive, so a decode to +inf
    instead of NaN would give +inf.
    """
    e, h, n, _ = shape
    g = torch.Generator(device="cuda").manual_seed(7)
    w1, s1 = _codes(e, 2 * n, h, g, 118, 122)
    w2, s2 = _codes(e, h, n, g, 118, 122)
    if case == "scale_fallback":
        s1[0, ::64, ::16] = 1
        s1[1, 5::64, 3::16] = 130
        s2[0, ::128, ::4] = 1
        s2[1, 7::128, 1::4] = 130
    elif case == "small_w1":
        s1 -= 66
    elif case == "nan_scale":
        w1[0, 64:96] = 0x22
        w1[0, n + 64 : n + 96] = 0x22
        w2[0, 3::512, 32:48] = 0x22
        s2[0, 3::512, 2] = 255
    op = (
        shuffle_weight_a16w4(w1, 16, True),
        shuffle_scale_a16w4(s1.view(e * 2 * n, h // 32), e, True),
        shuffle_weight_a16w4(w2, 16, False),
        shuffle_scale_a16w4(s2.view(e * h, n // 32), e, False),
    )
    return (w1, s1, w2, s2), op


def _routing(tokens, routing, generator, shape):
    e, _, _, top_k = shape
    if routing == "uniform":
        scores = torch.rand(
            (tokens, e), dtype=torch.float32, device="cuda", generator=generator
        )
        ids = torch.argsort(scores, dim=1)[:, :top_k]
    elif routing == "skewed":
        # Every token takes the same experts, in a different order.
        hot = torch.randperm(e, device="cuda", generator=generator)[:top_k]
        ids = torch.stack([hot.roll(t) for t in range(tokens)])
    else:
        # Experts 0 and 1 hold the scales of the "scale_fallback" weights.
        ids = torch.arange(top_k, device="cuda").repeat(tokens, 1)
    weights = torch.rand(
        (tokens, top_k), dtype=torch.float32, device="cuda", generator=generator
    )
    return weights / weights.sum(dim=1, keepdim=True), ids.to(torch.int32).contiguous()


def generate_moe_mxfp4_a8w4_small_m_inputs(
    tokens, routing="uniform", seed=0, case="regular", x_scale=1.0, shape=DSV4
):
    """(x, w1, w1_scale, w2, w2_scale, topk_weights, topk_ids) for the op, on the GPU."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((tokens, shape[1]), dtype=torch.float32, device="cuda", generator=g)
    x = (x * x_scale).to(torch.bfloat16)
    topk_weights, topk_ids = _routing(tokens, routing, g, shape)
    return (x, *_weights(case, shape)[1], topk_weights, topk_ids)


def _dequant(w, s):
    """fp32 [rows, cols] of E2M1 codes [rows, cols / 2] and E8M0 scales."""
    lut = torch.tensor(_E2M1 + [-v for v in _E2M1], dtype=torch.float32, device="cuda")
    values = torch.stack((lut[(w & 15).long()], lut[(w >> 4).long()]), dim=-1)
    scale = e8m0_to_f32(s).repeat_interleave(32, dim=-1)
    return values.flatten(-2) * scale


def _mxfp8(v):
    """MXFP8 round trip per 32 values: the smallest power-of-two scale that is not
    below amax / 448, E4M3 values."""
    blocks = v.reshape(-1, 32)
    amax = blocks.abs().amax(dim=1, keepdim=True).clamp_min(1e-10)
    mantissa, exponent = torch.frexp(amax * (1.0 / 448.0))
    scale = torch.ldexp(torch.ones_like(amax), exponent - (mantissa == 0.5).int())
    return ((blocks / scale).to(torch.float8_e4m3fn).float() * scale).reshape(v.shape)


def _reference(x, topk_weights, topk_ids, case="regular", limit=LIMIT, shape=DSV4):
    """The op in FP32 torch, route by route, with the same quantization points."""
    experts, hidden, n, top_k = shape
    w1, s1, w2, s2 = _weights(case, shape)[0]
    xq = _mxfp8(x.float())
    out = torch.zeros((x.shape[0], hidden), dtype=torch.float32, device="cuda")
    for t in range(x.shape[0]):
        for r in range(top_k):
            e = int(topk_ids[t, r])
            if not 0 <= e < experts:
                continue
            gate_up = _dequant(w1[e], s1[e]) @ xq[t]
            gate = gate_up[:n].clamp(max=limit)
            up = gate_up[n:].clamp(min=-limit, max=limit)
            y = _dequant(w2[e], s2[e]) @ _mxfp8(F.silu(gate) * up)
            out[t] += (topk_weights[t, r] * y).to(torch.bfloat16).float()
    return out.to(torch.bfloat16)


def _assert_matches(actual, expected):
    assert actual.dtype == torch.bfloat16 and actual.shape == expected.shape
    assert torch.isfinite(actual).all()
    error = (actual.float() - expected.float()).norm() / expected.float().norm()
    assert error <= REL_L2_TOL, f"relative L2 error {error:.3e}"


def _run(inputs, limit=LIMIT, **kwargs):
    return moe_mxfp4_a8w4_small_m(*inputs, swiglu_limit=limit, **kwargs)


@pytest.mark.parametrize("tokens", [1, 2])
@pytest.mark.parametrize("routing", ["uniform", "skewed"])
@pytest.mark.parametrize("limit", [LIMIT, 0.75])
@pytest.mark.parametrize("shape", [DSV4, OTHER], ids=["dsv4", "other"])
def test_moe_mxfp4_a8w4_small_m(tokens, routing, limit, shape):
    inputs = generate_moe_mxfp4_a8w4_small_m_inputs(
        tokens, routing, seed=tokens, shape=shape
    )
    x, topk_weights, topk_ids = inputs[0], inputs[5], inputs[6]
    expected = _reference(x, topk_weights, topk_ids, limit=limit, shape=shape)
    _assert_matches(_run(inputs, limit), expected)


@pytest.mark.parametrize("tokens", [1, 2])
@pytest.mark.parametrize("case", ["scale_fallback", "small_w1", "large_act"])
def test_moe_mxfp4_a8w4_small_m_scale_fallback(tokens, case):
    """Scales that the scaled MFMA does not take, so those tiles run in bf16: weight
    scales ("scale_fallback") and, for 2 tokens, input scales ("small_w1") and
    activation scales ("large_act": a high clamp and inputs that are 256 times
    larger)."""
    x_scale = {"scale_fallback": 1.0, "small_w1": 2.0**66, "large_act": 256.0}[case]
    limit = 1e4 if case == "large_act" else LIMIT
    weights = "regular" if case == "large_act" else case
    inputs = generate_moe_mxfp4_a8w4_small_m_inputs(
        tokens, "first", seed=3, case=weights, x_scale=x_scale
    )
    x, topk_weights, topk_ids = inputs[0], inputs[5], inputs[6]
    expected = _reference(x, topk_weights, topk_ids, weights, limit)
    _assert_matches(_run(inputs, limit), expected)


@pytest.mark.parametrize("tokens", [1, 2])
def test_moe_mxfp4_a8w4_small_m_nan_scale(tokens):
    """An E8M0 scale of 255 is NaN: the output columns that read it are NaN."""
    inputs = generate_moe_mxfp4_a8w4_small_m_inputs(tokens, "first", case="nan_scale")
    inputs = (inputs[0].abs(), *inputs[1:])
    x, topk_weights, topk_ids = inputs[0], inputs[5], inputs[6]
    expected = _reference(x, topk_weights, topk_ids, "nan_scale")
    actual = _run(inputs)
    nan = torch.isnan(expected)
    assert nan.any(dim=0).sum() == H // 512
    assert torch.equal(torch.isnan(actual), nan)
    _assert_matches(actual[:, ~nan[0]], expected[:, ~nan[0]])


@pytest.mark.parametrize("tokens", [1, 2])
def test_moe_mxfp4_a8w4_small_m_invalid_expert(tokens):
    """A route with an id outside [0, E) adds nothing."""
    inputs = generate_moe_mxfp4_a8w4_small_m_inputs(tokens, seed=5)
    x, topk_weights, topk_ids = inputs[0], inputs[5], inputs[6]
    topk_ids[:, 1] = -1
    topk_ids[-1, 4] = E
    expected = _reference(x, topk_weights, topk_ids)
    # The op writes its result into `output`; NaN marks what it does not write.
    output = torch.full((tokens, H), float("nan"), dtype=torch.bfloat16, device="cuda")
    _run(inputs, output=output)
    _assert_matches(output, expected)
