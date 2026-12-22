# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""a4w4_host_ops: the A4W4 host GEMM's epilogues and the MXFP4 LayerNorm quantize as ops.

The projections are checked against an FP32 reference on the dequantized MXFP4 operands.
``linear_to_a`` is checked bit for bit against AITER's MXFP4 quantize of the projection,
and with GELU against the quantize of torch's GELU of the FP32 reference; ``norm_quant``
against the quantize of torch's LayerNorm and affine. The last two allow rare one-ULP
BF16 flips.
"""

import pytest
import torch
import torch.nn.functional as F

from aiter.utility.fp4_utils import e8m0_to_f32, mxfp4_to_f32

try:
    from a4w4_host_test_utils import as_bytes, host_weight, is_gfx950, quant, scale_mask
except ModuleNotFoundError as e:
    if e.name != "a4w4_host_test_utils":
        raise
    from op_tests.a4w4_host_test_utils import (
        as_bytes,
        host_weight,
        is_gfx950,
        quant,
        scale_mask,
    )

pytestmark = pytest.mark.skipif(not is_gfx950(), reason="the A4W4 host needs gfx950")


def _weights(n, k, g):
    w = (torch.randn(n, k, device="cuda", generator=g) * k**-0.5).to(torch.bfloat16)
    codes, scales = host_weight(w)
    bias = torch.randn(n, device="cuda", generator=g) * 0.1
    return w, codes, scales, bias


def _dequantized(t):
    """The FP32 values the MFMA multiplies: the MXFP4 codes times their scales."""
    codes, scales = quant(t, shuffle=False)
    rows, k = t.shape
    values = mxfp4_to_f32(codes.view(torch.uint8)[:rows].clone())
    scales = e8m0_to_f32(scales.view(torch.uint8)[:rows, : k // 32].contiguous())
    return values * scales.repeat_interleave(32, dim=1)


def _close(expected, actual, label, rtol=2**-7, outliers=1e-3):
    """``actual`` within ``rtol`` of ``expected``, but for a fraction ``outliers``, and
    within 1e-3 RMS. The kernel and PyTorch add the K products in different orders: an
    FP32 result near a BF16 rounding boundary lands a step away."""
    e, a = expected.float(), actual.float()
    bad = ~torch.isclose(a, e, rtol=rtol, atol=1e-6)
    assert (
        bad.float().mean().item() <= outliers
    ), f"{label}: {int(bad.sum())} of {bad.numel()} outside rtol {rtol}"
    rms = ((a - e).pow(2).mean().sqrt() / e.pow(2).mean().sqrt()).item()
    assert rms <= 1e-3, f"{label}: RMS error {rms:.3g}"


def _a_close(got, want, rows, cols, label):
    """Two MXFP4 A of ``[rows, cols]`` the same, but for the code bytes of 1 group in 200
    and the scale of 1 in 2000: each one-ULP BF16 flip changes at most the 16 code bytes of
    its group, and rarely its scale."""
    mask = scale_mask(rows, cols)
    bad_codes = int((as_bytes(got[0]) != as_bytes(want[0])).sum())
    bad_scales = int((as_bytes(got[1]) != as_bytes(want[1]))[mask].sum())
    assert (
        bad_codes <= 16 * rows * cols // 32 // 200
    ), f"{label}: {bad_codes} code bytes"
    assert bad_scales <= rows * cols // 32 // 2000, f"{label}: {bad_scales} scale bytes"


@pytest.mark.parametrize("shape", [(1000, 1024, 2048), (9472, 5120, 5120)])
@torch.no_grad()
def test_linear(shape):
    from aiter.ops.flydsl.a4w4_host_ops import a4w4_host_linear

    m, n, k = shape
    g = torch.Generator(device="cuda").manual_seed(m)
    x = torch.randn(m, k, device="cuda", generator=g).to(torch.bfloat16)
    w, codes, scales, bias = _weights(n, k, g)
    a, a_scale = quant(x)
    y = (F.linear(_dequantized(x), _dequantized(w)) + bias).to(torch.bfloat16)
    got = a4w4_host_linear(a, a_scale, codes, scales, bias, rows=m, in_features=k)
    _close(y, got, "linear")

    residual = (torch.randn(m, n, device="cuda", generator=g) * 3).to(torch.bfloat16)
    gate = torch.randn(n, device="cuda", generator=g) * 0.5
    got = a4w4_host_linear(
        a,
        a_scale,
        codes,
        scales,
        bias,
        rows=m,
        in_features=k,
        residual=residual,
        gate=gate,
    )
    _close((residual.float() + gate * y.float()).to(torch.bfloat16), got, "gated")
    got = a4w4_host_linear(
        a, a_scale, codes, scales, bias, rows=m, in_features=k, residual=residual
    )
    _close((residual.float() + y.float()).to(torch.bfloat16), got, "residual")
    # The operands' bytes do too, and a wrong size is refused.
    got = a4w4_host_linear(
        a.view(torch.uint8),
        a_scale.view(torch.uint8),
        codes.view(torch.uint8),
        scales.view(torch.uint8),
        bias,
        rows=m,
        in_features=k,
    )
    _close(y, got, "linear on bytes")
    with pytest.raises(ValueError):
        a4w4_host_linear(a, a_scale, codes, scales, bias, rows=m + 256, in_features=k)


@pytest.mark.parametrize("gelu", [False, True])
@pytest.mark.parametrize("shape", [(1000, 1024, 1024), (9472, 13824, 5120)])
@torch.no_grad()
def test_linear_to_a(shape, gelu):
    from aiter.ops.flydsl.a4w4_host_ops import a4w4_host_linear, a4w4_host_linear_to_a

    m, n, k = shape
    g = torch.Generator(device="cuda").manual_seed(m + gelu)
    x = torch.randn(m, k, device="cuda", generator=g).to(torch.bfloat16)
    w, codes, scales, bias = _weights(n, k, g)
    a, a_scale = quant(x)
    got = a4w4_host_linear_to_a(
        a, a_scale, codes, scales, bias, rows=m, in_features=k, gelu=gelu
    )
    want = quant(torch.zeros(m, n, dtype=torch.bfloat16, device="cuda"))
    assert all(
        got[i].shape == want[i].shape and got[i].dtype == want[i].dtype
        for i in range(2)
    ), "the A's tensors differ from the quantize's in shape or dtype"
    if not gelu:
        c = a4w4_host_linear(a, a_scale, codes, scales, bias, rows=m, in_features=k)
        want = quant(c)
        mask = scale_mask(m, n)
        assert torch.equal(as_bytes(got[0]), as_bytes(want[0])), "codes"
        assert torch.equal(as_bytes(got[1])[mask], as_bytes(want[1])[mask]), "scales"
        return
    y = F.linear(_dequantized(x), _dequantized(w)) + bias
    want = quant(F.gelu(y, approximate="tanh").to(torch.bfloat16))
    _a_close(got, want, m, n, "GELU")


@pytest.mark.parametrize("add_one", [False, True])
@pytest.mark.parametrize("rows", [1000, 9472])
@torch.no_grad()
def test_norm_quant(rows, add_one):
    from aiter.ops.flydsl.a4w4_host_ops import norm_quant

    d, eps = 5120, 1e-6
    g = torch.Generator(device="cuda").manual_seed(rows + add_one)
    x = (torch.randn(rows, d, device="cuda", generator=g) * 4 + 1).to(torch.bfloat16)
    mul = torch.randn(d, device="cuda", generator=g) * 0.2 + (0 if add_one else 1)
    add = torch.randn(d, device="cuda", generator=g) * 0.1
    got = norm_quant(x, mul, add, eps=eps, add_one=add_one)
    y = F.layer_norm(x.float(), (d,), eps=eps) * (1 + mul if add_one else mul) + add
    _a_close(got, quant(y.to(torch.bfloat16)), rows, d, "norm_quant")


def test_unsupported():
    from aiter.ops.flydsl.a4w4_host_ops import a4w4_host_ops_unsupported

    assert a4w4_host_ops_unsupported(in_features=5120, norm_features=5120) is None
    assert "256" in a4w4_host_ops_unsupported(in_features=1000)
    assert "512" in a4w4_host_ops_unsupported(norm_features=1000)
    assert "2 GiB" in a4w4_host_ops_unsupported(in_features=5120, rows=2**20)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
