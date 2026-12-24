# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""gemm_a8w8_small_m (gfx942) against the paths it replaces."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

import aiter
from aiter.ops import gemm_op_a8w8
from aiter.ops.asm import gemm_a8w8_small_m as op

FP8, BF16 = torch.float8_e4m3fnuz, torch.bfloat16
ROWS = (1, 2, 3, 4, 5, 8, 13, 16)

needs_kernel = pytest.mark.skipif(
    not torch.cuda.is_available() or not op._on_mi300x(),
    reason="needs a gfx942 GPU with 304 compute units",
)


def fp8(shape, spread=False):
    if spread:
        x = torch.randn(shape, device="cuda") * torch.exp(
            torch.randn(shape, device="cuda") * 2
        )
        return x.clamp(-240, 240).to(FP8)
    code = torch.randint(0, 256, shape, dtype=torch.uint8, device="cuda")
    return torch.where(code == 128, 0, code).to(torch.uint8).view(FP8)


def weight(n, k, spread):
    w = torch.full((n, k + 256), float("nan"), device="cuda").to(FP8)[:, :k]
    return w.copy_(fp8((n, k), spread))


def scale(*shape):
    return torch.exp(torch.randn(shape, device="cuda")) * 1e-3


def blockscale_without_kernel(monkeypatch, *args):
    with monkeypatch.context() as patch:
        patch.setattr(op, "_BLOCK", {})
        return gemm_op_a8w8.gemm_a8w8_blockscale(*args)


@needs_kernel
@pytest.mark.parametrize("spread", [False, True])
@pytest.mark.parametrize("shape", op._BLOCK, ids=str)
def test_blockscale(monkeypatch, shape, spread):
    (n, k), g = shape, 128
    w, ws = weight(n, k, spread), scale(n // g, k // g)
    for m in ROWS:
        x, xs = fp8((m, k), spread), scale(m, k // g)
        small = op.gemm_a8w8_blockscale_small_m(x, w, xs, ws)
        assert (small is None) == (m > op._BLOCK[shape][-1][0]), m
        y = aiter.gemm_a8w8_blockscale(x, w, xs, ws)
        ref = blockscale_without_kernel(monkeypatch, x, w, xs, ws)
        assert torch.equal(y, ref), m


@needs_kernel
@pytest.mark.parametrize("spread", [False, True])
@pytest.mark.parametrize("shape", op._CHANNEL, ids=str)
def test_channel(shape, spread):
    n, k = shape
    w, ws = weight(n, k, spread), scale(n)
    for m in ROWS:
        x, xs = fp8((m, k), spread), scale(m, 1)
        y = op.gemm_a8w8_channel_small_m(x, w, xs, ws)
        if m > op._CHANNEL[shape][-1][0]:
            assert y is None, m
            continue
        ref = torch._scaled_mm(x, w.t(), out_dtype=BF16, scale_a=xs, scale_b=ws[None])
        assert torch.equal(y, ref), m


@needs_kernel
def test_uncovered_calls_return_none():
    n, k = 4096, 8192
    x, w, xs, ws = fp8((2, k)), fp8((n, k)), scale(2, 64), scale(32, 64)
    call = op.gemm_a8w8_blockscale_small_m
    assert call(x, w, xs, ws) is not None
    assert call(fp8((17, k)), w, scale(17, 64), ws) is None
    assert call(x[:, :4096], w[:, :4096], xs[:, :32], ws[:, :32]) is None
    assert call(x, w, xs.double(), ws) is None
    assert call(x, fp8((k, n)).t(), xs, ws) is None
    call, xs, ws, wide = (
        op.gemm_a8w8_channel_small_m,
        scale(2),
        scale(n),
        fp8((n, 2 * k)),
    )
    assert call(x, w, xs, ws) is not None
    assert call(x, wide, xs, ws) is None
    assert call(x, wide[:, : k // 2], xs, ws) is None


@needs_kernel
def test_fp16_output_uses_the_tuned_kernel(monkeypatch):
    def tuned(*args):
        raise LookupError

    monkeypatch.setattr(gemm_op_a8w8, "get_CKGEMM_config", tuned)
    args = fp8((2, 8192)), fp8((4096, 8192)), scale(2, 64), scale(32, 64)
    assert aiter.gemm_a8w8_blockscale(*args).dtype == BF16
    with pytest.raises(LookupError):
        aiter.gemm_a8w8_blockscale(*args, torch.float16)


@needs_kernel
def test_deterministic_calls_stay_on_ck(monkeypatch):
    def ck(*args, **kwargs):
        raise LookupError

    monkeypatch.setattr(gemm_op_a8w8, "gemm_a8w8_blockscale_ck", ck)
    args = fp8((2, 8192)), fp8((4096, 8192)), scale(2, 64), scale(32, 64)
    assert aiter.gemm_a8w8_blockscale(*args).dtype == BF16
    with pytest.raises(LookupError):
        aiter.gemm_a8w8_blockscale(*args, deterministic=True)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
