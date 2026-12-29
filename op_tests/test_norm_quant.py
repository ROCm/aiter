# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""norm_quant: LayerNorm + per-channel affine + MXFP6 A, and the same with per-token FP8.

A must decode to the torch reference's ``quant_mxfp6_gemm`` (the normalized row is rounded to
BF16 the same way, so the only differences come from the mean/variance summation order: rare
one-ULP BF16 flips).
"""

import pytest
import torch

import aiter
from aiter.test_common import checkAllclose

try:
    from a6w6_host_test_utils import a_masks, is_gfx950
except ModuleNotFoundError as e:
    if e.name != "a6w6_host_test_utils":
        raise
    from op_tests.a6w6_host_test_utils import a_masks, is_gfx950

pytestmark = pytest.mark.skipif(not is_gfx950(), reason="the kernels need gfx950")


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


def _fp8_segment(rows, d, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", generator=g)

    return (rand(rows, d) * 4 + 1).to(torch.bfloat16), rand(d) * 0.2, rand(d) * 0.1


# Rows a segment: one or two, work-groups of four rows that straddle the segments, and a
# segment without rows on either side.
@pytest.mark.parametrize("counts", [(1,), (1000,), (80, 4036), (7, 2), (0, 5), (5, 0)])
@pytest.mark.parametrize("d,add_one", [(3072, False), (3072, True), (512, False)])
@torch.no_grad()
def test_norm_quant_fp8(counts, d, add_one):
    """Every value within half an FP8 step of torch's LayerNorm and affine, whose mean and
    variance sum in another order."""
    from aiter.ops.flydsl.norm_quant_fp8 import norm_quant_fp8

    eps = 1e-6
    segments = [_fp8_segment(n, d, 10 * i + n) for i, n in enumerate(counts)]
    want = torch.cat(
        [_reference(x, 1 + m if add_one else m, a, eps) for x, m, a in segments]
    ).float()
    want_scale = want.abs().amax(1, keepdim=True) / 448
    codes, scales = norm_quant_fp8(segments, eps=eps, add_one=add_one)
    assert codes.shape == want.shape and scales.shape == want_scale.shape
    assert checkAllclose(want_scale, scales, rtol=2**-7, atol=0, msg="scale: ") == 0
    # Half an FP8 step, a sixteenth of the value or half the smallest step, and a BF16 flip.
    step = want.abs() * (1 / 16 + 2**-7) + want_scale * 2**-10
    assert bool(((codes.float() * scales - want).abs() <= step).all())


@torch.no_grad()
def test_norm_quant_fp8_bf16_vectors():
    """BF16 ``mul`` and ``add`` give the bits of the same values in FP32."""
    from aiter.ops.flydsl.norm_quant_fp8 import norm_quant_fp8

    segments = [
        (x, m.bfloat16(), a.bfloat16())
        for x, m, a in (_fp8_segment(n, 3072, n) for n in (80, 1000))
    ]
    wide = [(x, m.float(), a.float()) for x, m, a in segments]
    for add_one in (False, True):
        got = norm_quant_fp8(segments, eps=1e-6, add_one=add_one)
        want = norm_quant_fp8(wide, eps=1e-6, add_one=add_one)
        assert torch.equal(got[0].view(torch.uint8), want[0].view(torch.uint8))
        assert torch.equal(got[1], want[1])


@torch.no_grad()
def test_norm_quant_fp8_bounds_and_zero_row():
    """The launcher on a larger buffer: no byte past the last row changes, and a row of zeros
    whose ``add`` is zero gives zero codes, not NaN."""
    import flydsl.expr as fx

    from aiter.ops.flydsl.kernels.norm_quant import compile_norm_quant_fp8
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    d, rows = 512, 5  # the second work-group has three waves without a row
    x, mul, _ = _fp8_segment(rows, d, 0)
    x[2], add = 0, torch.zeros(d, device="cuda")
    codes = torch.full((rows + 4, d), 0x5A, dtype=torch.uint8, device="cuda")
    scales = torch.full((rows + 4,), -1.0, device="cuda")
    segment = [t.data_ptr() for t in (x, mul, add)]
    _run_compiled(
        compile_norm_quant_fp8(d, 1e-6),
        *segment,
        *segment,
        codes.data_ptr(),
        scales.data_ptr(),
        rows,
        rows,
        fx.Stream(torch.cuda.current_stream()),
    )
    torch.cuda.synchronize()
    assert bool((codes[rows:] == 0x5A).all()) and bool((scales[rows:] == -1).all())
    assert scales[2] == torch.tensor(1 / 448) and not (codes[2] & 0x7F).any()


@torch.no_grad()
def test_norm_quant_fp8_refuses():
    from aiter.ops.flydsl.norm_quant_fp8 import norm_quant_fp8

    x, mul, add = _fp8_segment(4, 512, 0)
    odd = torch.zeros(4 * 512 + 1, dtype=torch.bfloat16, device="cuda")[1:]
    for match, segments in (
        ("segments", []),
        ("segments", [(x, mul, add)] * 3),
        ("positive multiple of 512", [(x.view(8, 256), mul[:256], add[:256])]),
        ("x must", [(x.float(), mul, add)]),
        ("x must", [(x[:, None].expand(4, 2, 512), mul, add)]),
        ("x must", [(odd.view(4, 512), mul, add)]),  # not 4-byte aligned
        ("mul must", [(x, mul.double(), add)]),
        ("add must", [(x, mul.bfloat16(), add)]),  # two dtypes
        ("mul must", [(x, mul[:256], add)]),
        ("add must", [(x, mul, add), (x, mul, add.cpu())]),
    ):
        with pytest.raises(ValueError, match=match):
            norm_quant_fp8(segments, eps=1e-6)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
