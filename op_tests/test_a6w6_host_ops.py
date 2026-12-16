# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The A6W6 host ops (``a6w6_host_ops``) against PyTorch, which covers their plumbing as well
as their kernels.

- The plain projection, the gated residual and the residual with a gate of ones against an
  FP32 reference on the dequantized MXFP6 operands, rounded as the epilogue rounds them; the
  plain projection also within MXFP6 error of the BF16 one.
- The projection stored as the next GEMM's A: bit for bit ``quant_mxfp6_gemm`` of the plain
  projection's output, and with the tanh GELU, ``quant_mxfp6_gemm`` of torch's GELU of the
  FP32 reference, rounded to BF16 once as the epilogue rounds it, but for rare one-ULP flips.
- The LayerNorm quantize against ``quant_mxfp6_gemm`` of torch's LayerNorm and affine, but for
  rare one-ULP flips (the mean and variance sum in another order).
- The eligibility reason refuses what the kernels cannot run.
"""

import pytest
import torch
import torch.nn.functional as F

import aiter
from aiter.ops.gemm_op_a6w6 import _ceil, dequant_mxfp6_torch, quant_mxfp6_torch

try:
    from a6w6_host_test_utils import a_masks, is_gfx950
except ModuleNotFoundError as e:
    if e.name != "a6w6_host_test_utils":
        raise
    from op_tests.a6w6_host_test_utils import a_masks, is_gfx950

pytestmark = pytest.mark.skipif(not is_gfx950(), reason="the A6W6 host needs gfx950")


def _weights(n, k, g):
    from aiter.ops.flydsl.kernels.gemm_a6w6_4wave_host import host_weight_order

    w = (torch.randn(n, k, device="cuda", generator=g) * k**-0.5).to(torch.bfloat16)
    packed, scale = aiter.quant_mxfp6_gemm(w[host_weight_order(n).to(w.device)])
    bias = torch.randn(n, device="cuda", generator=g) * 0.1
    return w, packed, scale, bias


def _dequantized(t):
    """The FP32 values the MFMA multiplies: Hadamard-rotated, MXFP6-rounded, K padded.
    The rotation cancels in the product."""
    t = F.pad(t, (0, _ceil(t.shape[1], 128) - t.shape[1]))
    return dequant_mxfp6_torch(*quant_mxfp6_torch(t))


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
    """Two MXFP6 A of ``[rows, cols]`` the same on their rows' bytes, but for the code bytes
    of 1 group in 200 and the scale of 1 in 2000: each one-ULP BF16 flip changes at most
    the 24 bytes of its group, and rarely its scale."""
    codes, scales = a_masks(rows, cols)
    bad_codes = int((got[0].view(-1) != want[0].view(-1))[codes].sum())
    bad_scales = int((got[1].view(-1) != want[1].view(-1))[scales].sum())
    assert (
        bad_codes <= 24 * rows * cols // 32 // 200
    ), f"{label}: {bad_codes} code bytes"
    assert bad_scales <= rows * cols // 32 // 2000, f"{label}: {bad_scales} scale bytes"


@pytest.mark.parametrize("shape", [(1000, 1024, 2048), (9472, 5120, 5120)])
@torch.no_grad()
def test_linear(shape):
    from aiter.ops.flydsl.a6w6_host_ops import a6w6_host_linear

    m, n, k = shape
    g = torch.Generator(device="cuda").manual_seed(m)
    x = torch.randn(m, k, device="cuda", generator=g).to(torch.bfloat16)
    w, packed, scale, bias = _weights(n, k, g)
    a, a_scale = aiter.quant_mxfp6_gemm(x)
    y = (F.linear(_dequantized(x), _dequantized(w)) + bias).to(torch.bfloat16)
    got = a6w6_host_linear(a, a_scale, packed, scale, bias, rows=m, in_features=k)
    _close(y, got, "linear")
    exact = x.float() @ w.float().t() + bias
    rel = float((got.float() - exact).norm() / exact.norm())
    assert rel < 0.05, f"relative error {rel:.4f} against the BF16 projection"

    residual = (torch.randn(m, n, device="cuda", generator=g) * 3).to(torch.bfloat16)
    gate = torch.randn(n, device="cuda", generator=g) * 0.5
    got = a6w6_host_linear(
        a,
        a_scale,
        packed,
        scale,
        bias,
        rows=m,
        in_features=k,
        residual=residual,
        gate=gate,
    )
    _close((residual.float() + gate * y.float()).to(torch.bfloat16), got, "gated")
    got = a6w6_host_linear(
        a, a_scale, packed, scale, bias, rows=m, in_features=k, residual=residual
    )
    _close((residual.float() + y.float()).to(torch.bfloat16), got, "residual")
    with pytest.raises(ValueError):
        a6w6_host_linear(a, a_scale, packed, scale, bias, rows=m + 256, in_features=k)


@pytest.mark.parametrize("gelu", [False, True])
@pytest.mark.parametrize("shape", [(1000, 1024, 1024), (9472, 13824, 5120)])
@torch.no_grad()
def test_linear_to_a(shape, gelu):
    from aiter.ops.flydsl.a6w6_host_ops import a6w6_host_linear, a6w6_host_linear_to_a

    m, n, k = shape
    g = torch.Generator(device="cuda").manual_seed(m + gelu)
    x = torch.randn(m, k, device="cuda", generator=g).to(torch.bfloat16)
    w, packed, scale, bias = _weights(n, k, g)
    a, a_scale = aiter.quant_mxfp6_gemm(x)
    got = a6w6_host_linear_to_a(
        a, a_scale, packed, scale, bias, rows=m, in_features=k, gelu=gelu
    )
    if not gelu:
        c = a6w6_host_linear(a, a_scale, packed, scale, bias, rows=m, in_features=k)
        codes, scales = a_masks(m, n)
        want = aiter.quant_mxfp6_gemm(c)
        assert torch.equal(got[0].view(-1)[codes], want[0].view(-1)[codes]), "codes"
        assert torch.equal(got[1].view(-1)[scales], want[1].view(-1)[scales]), "scales"
        return
    y = F.linear(_dequantized(x), _dequantized(w)) + bias
    want = aiter.quant_mxfp6_gemm(F.gelu(y, approximate="tanh").to(torch.bfloat16))
    _a_close(got, want, m, n, "GELU")


@pytest.mark.parametrize("add_one", [False, True])
@pytest.mark.parametrize("rows", [1000, 9472])
@torch.no_grad()
def test_norm_quant(rows, add_one):
    from aiter.ops.flydsl.a6w6_host_ops import norm_quant

    d, eps = 5120, 1e-6
    g = torch.Generator(device="cuda").manual_seed(rows + add_one)
    x = (torch.randn(rows, d, device="cuda", generator=g) * 4 + 1).to(torch.bfloat16)
    mul = torch.randn(d, device="cuda", generator=g) * 0.2 + (0 if add_one else 1)
    add = torch.randn(d, device="cuda", generator=g) * 0.1
    got = norm_quant(x, mul, add, eps=eps, add_one=add_one)
    y = F.layer_norm(x.float(), (d,), eps=eps) * (1 + mul if add_one else mul) + add
    _a_close(got, aiter.quant_mxfp6_gemm(y.to(torch.bfloat16)), rows, d, "norm_quant")


def test_unsupported():
    from aiter.ops.flydsl.a6w6_host_ops import a6w6_host_ops_unsupported

    assert a6w6_host_ops_unsupported(in_features=5120, norm_features=5120) is None
    assert "128" in a6w6_host_ops_unsupported(in_features=1000)
    assert "512" in a6w6_host_ops_unsupported(norm_features=1000)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
