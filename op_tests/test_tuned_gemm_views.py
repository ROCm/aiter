# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Stride contracts of the tuned A16W16 dispatcher and its native providers."""

import importlib

import pytest
import torch

from aiter.ops.opus import _arch

gemm = importlib.import_module("aiter.tuned_gemm")


@pytest.mark.parametrize("provider", ["asm", "opus"])
@pytest.mark.parametrize("strided_input", [None, "activation", "weight"])
def test_mm_preserves_input_strides_and_output_padding(
    monkeypatch, provider, strided_input
):
    m, n, k = 4, 6, 8
    x = torch.arange(m * k * 2, dtype=torch.bfloat16).view(m, -1)
    w = torch.arange(n * k * 2, dtype=torch.bfloat16).view(n, -1)
    x = x[:, ::2] if strided_input == "activation" else x[:, :k]
    w = w[:, ::2] if strided_input == "weight" else w[:, :k]
    storage = torch.full((m, n + 3), -7.0)
    out = storage[:, 1 : 1 + n]
    expected = x.float() @ w.float().T
    launched = []

    def native(a, b, y, *args, **kwargs):
        launched.append(provider)
        assert a.stride(1) == b.stride(1) == 1
        assert y.is_contiguous()
        y.copy_(a.float() @ b.float().T)
        return y

    monkeypatch.setattr(_arch, "_device_arch_and_cu", lambda device: ("gfx942", 80))
    monkeypatch.setattr(
        gemm,
        "get_GEMM_A16W16_config",
        lambda **kwargs: {"libtype": provider, "solidx": 1},
    )
    monkeypatch.setattr(gemm, "gemm_a16w16_asm", native)
    monkeypatch.setattr(gemm, "_opus_launch", native)
    result = gemm.tgemm.mm(x, w, otype=torch.float32, out=out)
    assert result.data_ptr() == out.data_ptr()
    assert result.stride() == out.stride()
    assert torch.equal(out, expected)
    assert torch.all(storage[:, :1] == -7) and torch.all(storage[:, 1 + n :] == -7)
    assert launched == ([provider] if strided_input is None else [])


def test_opus_unavailable_preserves_out(monkeypatch):
    x = torch.ones(3, 4, dtype=torch.bfloat16)
    w = torch.ones(2, 4, dtype=torch.bfloat16)
    out = torch.full((3, 2), -1.0)
    monkeypatch.setattr(gemm, "_opus_launch", None)
    result = gemm.opus_gemm(x, w, 0, otype=torch.float32, out=out)
    assert result.data_ptr() == out.data_ptr()
    assert torch.all(out == 4)


@pytest.mark.parametrize("provider,m", [("asm", 8), ("opus", 352)])
@pytest.mark.parametrize("stride_k", [1, 2])
def test_mi308x_compressor_strided_views(monkeypatch, provider, m, stride_k):
    if not torch.cuda.is_available() or _arch._device_arch_and_cu(
        torch.device("cuda", 0)
    ) != ("gfx942", 80):
        pytest.skip("MI308X compressor config")
    n, k = 1024, 5120
    device = torch.device("cuda", 0)
    generator = torch.Generator(device=device).manual_seed(9450)
    x = torch.randn(m, k, device=device, dtype=torch.bfloat16, generator=generator)
    raw = torch.randn(
        n, k * stride_k, device=device, dtype=torch.bfloat16, generator=generator
    )
    w = raw[:, ::stride_k]
    cfg = (
        {
            "libtype": "asm",
            "solidx": 1,
            "splitK": 5,
            "kernelName": "_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE",
        }
        if provider == "asm"
        else {"libtype": "opus", "solidx": 4, "splitK": 3}
    )
    monkeypatch.setattr(gemm, "get_GEMM_A16W16_config", lambda **kwargs: cfg)
    contiguous = gemm.tgemm.mm(x, w.contiguous(), otype=torch.float32)
    storage = torch.full((m, n + 16), 1048576.0, device=device)
    out = storage[:, :n]
    result = gemm.tgemm.mm(x, w, otype=torch.float32, out=out)
    assert result.data_ptr() == out.data_ptr() and result.stride() == (n + 16, 1)
    assert torch.all(storage[:, n:] == 1048576.0)
    ref = x.float() @ w.float().T
    for actual in (contiguous, out):
        assert (actual - ref).norm() / ref.norm() < 1e-4
    torch.testing.assert_close(out, contiguous, atol=0.015, rtol=1e-4)
