# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""norm_quant: LayerNorm + per-channel affine + MXFP6 A.

A must decode to the torch reference's ``quant_mxfp6_gemm`` (the normalized row is rounded to
BF16 the same way, so the only differences come from the mean/variance summation order: rare
one-ULP BF16 flips).
"""

import pytest
import torch

import aiter

try:
    from a6w6_host_test_utils import a_masks, is_gfx950
except ModuleNotFoundError as e:
    if e.name != "a6w6_host_test_utils":
        raise
    from op_tests.a6w6_host_test_utils import a_masks, is_gfx950

pytestmark = pytest.mark.skipif(not is_gfx950(), reason="the MXFP6 store needs gfx950")


def _reference(x, mul, add, eps):
    xf = x.float()
    y = torch.nn.functional.layer_norm(xf, (xf.shape[-1],), eps=eps)
    return (y * mul + add).to(torch.bfloat16)


@pytest.mark.parametrize("rows", [1000, 9472])
@pytest.mark.parametrize("add_one", [False, True])
@torch.no_grad()
def test_norm_quant(rows, add_one):
    import flydsl.expr as fx

    from aiter.ops.flydsl.kernels.norm_quant import compile_norm_quant
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    D, eps = 5120, 1e-6
    g = torch.Generator(device="cuda").manual_seed(rows + add_one)
    x = (torch.randn(rows, D, device="cuda", generator=g) * 4 + 1).to(torch.bfloat16)
    mul = torch.randn(D, device="cuda", generator=g) * (0.2 if add_one else 1.0)
    add = torch.randn(D, device="cuda", generator=g) * 0.1
    want_a, want_s = aiter.quant_mxfp6_gemm(
        _reference(x, 1 + mul if add_one else mul, add, eps)
    )
    a, s = torch.zeros_like(want_a), torch.zeros_like(want_s)
    _run_compiled(
        compile_norm_quant(D, eps, add_one=add_one),
        x.data_ptr(),
        mul.data_ptr(),
        add.data_ptr(),
        a.data_ptr(),
        s.data_ptr(),
        rows,
        fx.Stream(torch.cuda.current_stream()),
    )
    torch.cuda.synchronize()
    codes, scales = a_masks(rows, D)
    bad_codes = int((a.view(-1) != want_a.view(-1))[codes].sum())
    bad_scales = int((s.view(-1) != want_s.view(-1))[scales].sum())
    # Each BF16 flip changes at most the 24-byte group it is in (and rarely its scale).
    assert bad_codes <= 24 * rows * D // 32 // 200, f"{bad_codes} code bytes differ"
    assert bad_scales <= rows * D // 32 // 2000, f"{bad_scales} scale bytes differ"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
