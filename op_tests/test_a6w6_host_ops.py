# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The A6W6 host ops (``a6w6_host_ops``) against their kernels launched by hand.

Each op must give, bit for bit, what its kernel gives when launched directly with the same
operands: the plain projection and the gated residual, the projection stored as the next
GEMM's A (with and without GELU, compared through that next GEMM, as an A's guard tiles and
padding rows are unset), and the LayerNorm quantize. The plain projection must also be
within MXFP6 error of the BF16 one.
"""

import pytest
import torch

import aiter
from aiter.jit.utils.chip_info import get_cu_num


def _weights(n, k, g):
    from aiter.ops.flydsl.kernels.gemm_a6w6_4wave_host import host_weight_order

    w = (torch.randn(n, k, device="cuda", generator=g) * k**-0.5).to(torch.bfloat16)
    packed, scale = aiter.quant_mxfp6_gemm(w[host_weight_order(n).to(w.device)])
    bias = torch.randn(n, device="cuda", generator=g) * 0.1
    return w, packed, scale, bias


def _launch(k, m, n, a, a_scale, w, w_scale, bias, runtime=None, out=None, **options):
    """The host GEMM launched by hand, as its callers did before the ops existed."""
    import flydsl.expr as fx

    from aiter.ops.flydsl.kernels.gemm_a6w6_4wave_host import compile_a6w6_host_4w
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    if out is None:
        out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
    kernel = compile_a6w6_host_4w(K=k, num_cu=get_cu_num(), bias=True, **options)
    _run_compiled(
        kernel,
        a.view(-1),
        w.view(-1),
        out.view(-1),
        a_scale.view(-1),
        w_scale.view(-1),
        bias,
        bias[:1],
        bias[:1],
        *(kernel.slots(**runtime) if runtime else ()),
        m,
        n,
        fx.Stream(torch.cuda.current_stream()),
    )
    return out


def _same(got, want, label):
    wrong = int((got.view(torch.int16) != want.view(torch.int16)).sum())
    assert wrong == 0, f"{label}: {wrong} of {got.numel()} differ"


@pytest.mark.parametrize("shape", [(1000, 1024, 2048), (9472, 5120, 5120)])
@torch.no_grad()
def test_linear(shape):
    from aiter.ops.flydsl.a6w6_host_ops import a6w6_host_linear

    m, n, k = shape
    g = torch.Generator(device="cuda").manual_seed(m)
    x = torch.randn(m, k, device="cuda", generator=g).to(torch.bfloat16)
    w, packed, scale, bias = _weights(n, k, g)
    a, a_scale = aiter.quant_mxfp6_gemm(x)
    got = a6w6_host_linear(a, a_scale, packed, scale, bias, rows=m, in_features=k)
    _same(got, _launch(k, m, n, a, a_scale, packed, scale, bias), "linear")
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
    want = _launch(
        k,
        m,
        n,
        a,
        a_scale,
        packed,
        scale,
        bias,
        {"residual": residual.data_ptr(), "gate": gate.data_ptr()},
        residual_gate=True,
    )
    _same(got, want, "gated residual")
    got = a6w6_host_linear(
        a, a_scale, packed, scale, bias, rows=m, in_features=k, residual=residual
    )
    want = _launch(
        k,
        m,
        n,
        a,
        a_scale,
        packed,
        scale,
        bias,
        {"residual": residual.data_ptr()},
        residual_gate=True,
        gate_ones=True,
    )
    _same(got, want, "residual")
    with pytest.raises(ValueError):
        a6w6_host_linear(a, a_scale, packed, scale, bias, rows=m + 256, in_features=k)


@pytest.mark.parametrize("gelu", [False, True])
@pytest.mark.parametrize("shape", [(1000, 1024, 1024), (9472, 13824, 5120)])
@torch.no_grad()
def test_linear_to_a(shape, gelu):
    from aiter.ops.flydsl.a6w6_host_ops import a6w6_host_linear, a6w6_host_linear_to_a
    from aiter.ops.gemm_op_a6w6 import mxfp6_gemm_pack_size

    m, n, k = shape
    g = torch.Generator(device="cuda").manual_seed(m + gelu)
    x = torch.randn(m, k, device="cuda", generator=g).to(torch.bfloat16)
    _, packed, scale, bias = _weights(n, k, g)
    _, packed2, scale2, bias2 = _weights(1024, n, g)
    a, a_scale = aiter.quant_mxfp6_gemm(x)
    got = a6w6_host_linear_to_a(
        a, a_scale, packed, scale, bias, rows=m, in_features=k, gelu=gelu
    )
    sizes = mxfp6_gemm_pack_size(m, n)
    want = tuple(torch.zeros(s, dtype=torch.uint8, device="cuda") for s in sizes)
    _launch(
        k,
        m,
        n,
        a,
        a_scale,
        packed,
        scale,
        bias,
        {"a_packed": want[0].data_ptr(), "a_scales": want[1].data_ptr()},
        out=bias[:1],
        out_a=True,
        gelu=gelu,
        out_c=False,
    )

    def following(pair):
        return a6w6_host_linear(*pair, packed2, scale2, bias2, rows=m, in_features=n)

    _same(following(got), following(want), "the next GEMM on the stored A")


@pytest.mark.parametrize("add_one", [False, True])
@pytest.mark.parametrize("rows", [1000, 9472])
@torch.no_grad()
def test_norm_quant(rows, add_one):
    import flydsl.expr as fx

    from aiter.ops.flydsl.a6w6_host_ops import a6w6_host_linear, norm_quant
    from aiter.ops.flydsl.kernels.residual_norm_quant import compile_residual_norm_quant
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
    from aiter.ops.gemm_op_a6w6 import mxfp6_gemm_pack_size

    d, eps = 5120, 1e-6
    g = torch.Generator(device="cuda").manual_seed(rows + add_one)
    x = (torch.randn(rows, d, device="cuda", generator=g) * 4 + 1).to(torch.bfloat16)
    mul = torch.randn(d, device="cuda", generator=g) * 0.2 + (0 if add_one else 1)
    add = torch.randn(d, device="cuda", generator=g) * 0.1
    got = norm_quant(x, mul, add, eps=eps, add_one=add_one)
    want = tuple(
        torch.zeros(s, dtype=torch.uint8, device="cuda")
        for s in mxfp6_gemm_pack_size(rows, d)
    )
    _run_compiled(
        compile_residual_norm_quant(d, eps, residual=False, add_one=add_one),
        0,
        x.data_ptr(),
        0,
        mul.data_ptr(),
        add.data_ptr(),
        0,
        want[0].data_ptr(),
        want[1].data_ptr(),
        rows,
        fx.Stream(torch.cuda.current_stream()),
    )
    _, packed, scale, bias = _weights(1024, d, g)

    def following(pair):
        return a6w6_host_linear(*pair, packed, scale, bias, rows=rows, in_features=d)

    _same(following(got), following(want), "the next GEMM on the LayerNorm's A")
