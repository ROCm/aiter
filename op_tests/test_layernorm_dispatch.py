# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Regression coverage for public LayerNorm names and the portable fallback."""

import pytest
import torch
import torch.nn.functional as F

import aiter
from aiter.ops import norm


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("add", [False, True])
@pytest.mark.parametrize("quant", [None, "smoothquant", "dynamicquant"])
def test_layernorm_dispatch(monkeypatch, fallback, dtype, add, quant):
    if fallback:
        monkeypatch.setattr(norm, "get_gfx", lambda: "gfx90a")
        monkeypatch.setattr(norm, "ENABLE_CK", True)
        assert not norm._use_flydsl()

    torch.manual_seed(42)
    m, n = 7, 129

    def rand(*shape):
        return torch.randn(*shape, dtype=dtype, device="cuda")

    x = rand(m, n + 3)[:, :n]
    w, b, xb = rand(n, 2)[:, 0], rand(n), rand(n)
    args = [x]
    expected = x.float() + xb.float()
    if add:
        residual = rand(m, n + 5)[:, :n]
        residual_out = rand(n, m).T
        args.extend([residual, residual_out])
        expected = expected + residual.float()
    expected_residual = expected.to(dtype)
    ref = F.layer_norm(expected_residual.float(), (n,), w.float(), b.float())
    name = "layernorm2d_fwd" + ("_with_add" if add else "")
    if quant:
        name += ("_" if add else "_with_") + quant
        if quant == "smoothquant":
            xs = torch.rand(n, 2, device="cuda")[:, 0]
            args.append(xs)
            ref *= xs
        scales = torch.full((m, 2), -1.0, device="cuda")
        args.append(scales[:, 0])
        out = torch.empty((n, m), device="cuda", dtype=torch.int8).T
    elif add:
        out = rand(n, m).T

    if quant or add:
        args.insert(0, out)
    args.extend([w, b, 1e-5, xb])
    names = [name]
    if not quant and not add:
        names.append("layer_norm")
    if quant != "dynamicquant":
        names += [key + "_ck" for key in names]
    for key in names:
        assert hasattr(torch.ops.aiter, key)
        if add:
            residual_out.fill_(float("nan"))
        if quant:
            scales[:, 0].fill_(float("nan"))
            out.fill_(-128)
        elif add:
            out.fill_(float("nan"))
        result = getattr(aiter, key)(*args)
        if quant or add:
            assert result is None
            result = out
        if add:
            torch.testing.assert_close(
                residual_out, expected_residual, rtol=0.01, atol=0.02
            )
        if quant:
            scale = ref.abs().amax(dim=1) / 127
            torch.testing.assert_close(scales[:, 0], scale, rtol=0.02, atol=0.0002)
            assert torch.all(scales[:, 1] == -1)
            torch.testing.assert_close(
                result.float(), torch.trunc(ref / scale[:, None]), atol=2, rtol=0
            )
        else:
            torch.testing.assert_close(result.float(), ref, rtol=0.02, atol=0.04)


@pytest.mark.parametrize("m", [1, 1024])
def test_plain_layernorm_batch(m):
    x = torch.randn(m, 4096, dtype=torch.bfloat16, device="cuda")
    w, b = torch.randn_like(x[0]), torch.randn_like(x[0])
    ref = F.layer_norm(x, (4096,), w, b)
    torch.testing.assert_close(aiter.layer_norm(x, w, b), ref, atol=0.032, rtol=0.01)


def test_fallback_affine_and_input_bias(monkeypatch):
    monkeypatch.setattr(norm, "get_gfx", lambda: "gfx90a")
    monkeypatch.setattr(norm, "ENABLE_CK", True)
    x = torch.full((5, 32), 256.0, dtype=torch.bfloat16, device="cuda")
    w, b = torch.ones_like(x[0]), torch.zeros_like(x[0])
    with pytest.raises(RuntimeError, match="weight/bias"):
        aiter.layer_norm(x, w.float(), b)
    xb = torch.arange(32, device="cuda", dtype=x.dtype) / 64
    ref = F.layer_norm(x.float() + xb, (32,)).to(x.dtype)
    torch.testing.assert_close(aiter.layer_norm_ck(x, w, b, 1e-5, xb), ref)
    residual = -x
    saved, y = torch.empty_like(x), torch.empty_like(x)
    aiter.layernorm2d_fwd_with_add(y, x, residual, saved, w, b, 1e-5, xb)
    torch.testing.assert_close(saved, xb.expand_as(x))
    torch.testing.assert_close(y, ref)


@pytest.mark.parametrize("enabled", [True, False])
def test_fallback_3d_and_empty(monkeypatch, enabled):
    monkeypatch.setattr(norm, "get_gfx", lambda: "gfx1250-strict")
    monkeypatch.setattr(norm, "ENABLE_CK", enabled)
    x = torch.randn(2, 3, 32, device="cuda", dtype=torch.float32).transpose(0, 1)
    w, b = torch.randn_like(x[0, 0]), torch.randn_like(x[0, 0])
    xb = torch.randn_like(x)
    y = aiter.layer_norm(x, w, b, 1e-5, xb)
    assert y.stride() == x.stride()
    torch.testing.assert_close(y, F.layer_norm(x + xb, (32,), w, b))
    assert aiter.layer_norm(x[:0], w, b).shape == x[:0].shape


@pytest.mark.parametrize("add", [False, True])
def test_smoothquant_fp8(add):
    m, n = 8, 128
    x = torch.randn(m, n, dtype=torch.bfloat16, device="cuda")
    w, b = torch.randn_like(x[0]), torch.randn_like(x[0])
    xs = torch.rand(n, device="cuda")
    ys = torch.empty(m, device="cuda")
    y = torch.empty_like(x, dtype=aiter.dtypes.fp8)
    if add:
        r = torch.randn_like(x)
        saved = torch.empty_like(x)
        aiter.layernorm2d_fwd_with_add_smoothquant(y, x, r, saved, xs, ys, w, b, 1e-5)
        torch.testing.assert_close(saved, x + r)
        x = saved
    else:
        aiter.layernorm2d_fwd_with_smoothquant(y, x, xs, ys, w, b, 1e-5)
    ref = F.layer_norm(x.float(), (n,), w.float(), b.float()) * xs
    scale = ref.abs().amax(1) / torch.finfo(y.dtype).max
    torch.testing.assert_close(ys, scale, atol=1e-5, rtol=0.01)
    torch.testing.assert_close(y.float() * ys[:, None], ref, atol=0.001, rtol=0.07)


@pytest.mark.parametrize("fallback", [False, True])
def test_layernorm_empty_columns_and_padded_output(monkeypatch, fallback):
    if fallback:
        monkeypatch.setattr(norm, "get_gfx", lambda: "gfx90a")
        monkeypatch.setattr(norm, "ENABLE_CK", True)
    x = torch.randn(3, 6, device="cuda", dtype=torch.float16)
    w, b = torch.ones_like(x[0]), torch.zeros_like(x[0])
    empty = x.view(1, 3, 6)[..., :0]
    assert aiter.layer_norm(empty, w[:0], b[:0]).shape == empty.shape
    aiter.layernorm2d_fwd_with_add(
        torch.empty_like(empty),
        empty,
        empty,
        torch.empty_like(empty),
        w[:0],
        b[:0],
        1e-5,
    )
    # The output has the right number of elements but no [3, 6] row view.
    dst = x.new_full((2, 11), -99)
    saved = torch.empty_like(x)
    torch.ops.aiter.layernorm2d_fwd_with_add_ck(dst[:, :9], x, x, saved, w, b, 1e-5)
    torch.testing.assert_close(saved, x + x)
    ref = F.layer_norm(saved.float(), (6,)).to(x.dtype)
    torch.testing.assert_close(dst[:, :9], ref.view(2, 9))
    assert torch.all(dst[:, 9:] == -99)


def test_fallback_smoothquant_types(monkeypatch):
    monkeypatch.setattr(norm, "get_gfx", lambda: "gfx90a")
    monkeypatch.setattr(norm, "ENABLE_CK", True)
    x = torch.randn(4, 64, device="cuda", dtype=torch.bfloat16)
    w = torch.ones_like(x[0])
    ys = torch.empty(4, device="cuda")
    with pytest.raises(RuntimeError, match="writes int8"):
        aiter.layernorm2d_fwd_with_smoothquant(x, x, w.float(), ys, w, w, 1e-5)
    with pytest.raises(RuntimeError, match="fp32"):
        aiter.layernorm2d_fwd_with_smoothquant(x.to(torch.int8), x, w, ys, w, w, 1e-5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
