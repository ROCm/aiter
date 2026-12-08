# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""residual_norm_quant: gated residual + LayerNorm + per-channel affine + MXFP6 A.

The new residual must match torch bit for bit; A must decode to the torch reference's
``quant_mxfp6_gemm`` (the normalized row is rounded to BF16 the same way, so the only
differences come from the mean/variance summation order: rare one-ULP BF16 flips).
"""

import pytest
import torch

import aiter


def _reference(x, res, gate, mul, add, eps):
    r = (res.float() + x.float() * gate).to(torch.bfloat16)
    rf = r.float()
    y = torch.nn.functional.layer_norm(rf, (rf.shape[-1],), eps=eps)
    return r, (y * mul + add).to(torch.bfloat16)


@pytest.mark.parametrize("rows", [1000, 9472])
@pytest.mark.parametrize(
    "mode", ["gated_mod", "plain_affine", "no_residual", "no_residual_add_one"]
)
@torch.no_grad()
def test_residual_norm_quant(rows, mode):
    import flydsl.expr as fx

    from aiter.ops.flydsl.kernels.residual_norm_quant import compile_residual_norm_quant
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    D, eps = 5120, 1e-6
    g = torch.Generator(device="cuda").manual_seed(rows)
    x = torch.randn(rows, D, device="cuda", generator=g).to(torch.bfloat16)
    res = (torch.randn(rows, D, device="cuda", generator=g) * 4 + 1).to(torch.bfloat16)
    if mode == "gated_mod":
        gate = torch.randn(D, device="cuda", generator=g) * 0.3
        mul = 1 + torch.randn(D, device="cuda", generator=g) * 0.2
        add = torch.randn(D, device="cuda", generator=g) * 0.1
    else:
        gate = torch.ones(D, device="cuda")
        mul = torch.randn(D, device="cuda", generator=g)
        add = torch.randn(D, device="cuda", generator=g) * 0.1
    scale = None
    if mode.startswith("no_residual"):
        x = torch.zeros_like(x)
    if mode == "no_residual_add_one":
        scale = torch.randn(D, device="cuda", generator=g) * 0.2
        mul = 1 + scale
    want_r, want_y = _reference(x, res, gate, mul, add, eps)
    want_a, want_s = aiter.quant_mxfp6_gemm(want_y)
    a, s = torch.zeros_like(want_a), torch.zeros_like(want_s)
    r_out = res.clone()  # in place
    if mode.startswith("no_residual"):
        _run_compiled(
            compile_residual_norm_quant(
                D, eps, residual=False, add_one=scale is not None
            ),
            0,
            r_out.data_ptr(),
            0,
            (mul if scale is None else scale).data_ptr(),
            add.data_ptr(),
            0,
            a.data_ptr(),
            s.data_ptr(),
            rows,
            fx.Stream(torch.cuda.current_stream()),
        )
    else:
        _run_compiled(
            compile_residual_norm_quant(D, eps),
            x.data_ptr(),
            r_out.data_ptr(),
            gate.data_ptr(),
            mul.data_ptr(),
            add.data_ptr(),
            r_out.data_ptr(),
            a.data_ptr(),
            s.data_ptr(),
            rows,
            fx.Stream(torch.cuda.current_stream()),
        )
    torch.cuda.synchronize()
    assert torch.equal(
        r_out.view(torch.int16), want_r.view(torch.int16)
    ), "residual differs"
    from op_tests.test_gemm_a6w6_host_consumer import _a_masks

    codes, scales = _a_masks(rows, D, a.numel(), s.numel())
    bad_codes = int((a.view(-1) != want_a.view(-1))[codes].sum())
    bad_scales = int((s.view(-1) != want_s.view(-1))[scales].sum())
    # Each BF16 flip changes at most the 24-byte group it is in (and rarely its scale).
    assert bad_codes <= 24 * rows * D // 32 // 200, f"{bad_codes} code bytes differ"
    assert bad_scales <= rows * D // 32 // 2000, f"{bad_scales} scale bytes differ"
