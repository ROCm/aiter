# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU-only tests for the experimental wrapper; the native launch is mocked."""

import sys

import pytest
import torch

from aiter.ops import mha


@pytest.fixture
def inputs():
    q = torch.empty((1, 128, 2, 64), dtype=torch.float8_e4m3fn).transpose(1, 2)
    k = torch.empty((2, 16, 256, 64), dtype=torch.float8_e4m3fn)
    v = torch.empty_like(k)
    page_table = torch.tensor([[1, 0]], dtype=torch.int32)
    return q, k, v, page_table


def test_experimental_gate(monkeypatch, inputs):
    monkeypatch.setattr(mha, "is_experimental_enabled", lambda: False)
    with pytest.raises(RuntimeError, match="AITER_ENABLE_EXPERIMENTAL"):
        mha._muse_mha_fp8_paged(*inputs, 257, 1.0, 1.0, 1.0)


def test_paged_wrapper_prepares_scales_and_output(monkeypatch, inputs):
    monkeypatch.setattr(mha, "is_experimental_enabled", lambda: True)
    monkeypatch.setattr(mha, "require_gfx1250_asm", lambda _: None)
    calls = []
    monkeypatch.setattr(
        mha, "_muse_mha_fp8_paged_asm", lambda *args: calls.append(args)
    )

    out, lse = mha._muse_mha_fp8_paged(
        *inputs, 257, 0.5, 3.0, 1.5, softmax_scale=0.25, window_size=2048
    )
    assert len(calls) == 1
    q, k, v, page_table, unit_scales, native_out, native_lse, *scalars = calls[0]
    assert (q, k, v, page_table) == inputs
    assert unit_scales.dtype == torch.uint8 and torch.all(unit_scales == 0x7F)
    assert unit_scales.numel() >= 128 * 256 * 2 + 4096
    assert native_out is out and native_lse is lse
    assert out.shape == (1, 2, 128, 64) and out.dtype == torch.bfloat16
    assert out.stride() == (16384, 64, 128, 1)
    assert lse.shape == (1, 128, 2) and lse.dtype == torch.float32
    # The native scalar folds q_scale * k_scale * softmax_scale = 0.5 * 3 * 0.25.
    assert scalars == [257, 0.375, 1.5, 2048]


@pytest.mark.parametrize(
    "kv_len,q_scale,window_size",
    [(1, 1.0, 0), (257, 0.0, 0), (257, float("nan"), 0), (257, 1.0, -1)],
)
def test_paged_wrapper_rejects_invalid_parameters(
    monkeypatch, inputs, kv_len, q_scale, window_size
):
    monkeypatch.setattr(mha, "is_experimental_enabled", lambda: True)
    monkeypatch.setattr(mha, "require_gfx1250_asm", lambda _: None)
    with pytest.raises(ValueError):
        mha._muse_mha_fp8_paged(
            *inputs, kv_len, q_scale, 1.0, 1.0, window_size=window_size
        )


def test_paged_wrapper_sizes_batched_multi_tile_outputs(monkeypatch):
    monkeypatch.setattr(mha, "is_experimental_enabled", lambda: True)
    monkeypatch.setattr(mha, "require_gfx1250_asm", lambda _: None)
    calls = []
    monkeypatch.setattr(
        mha, "_muse_mha_fp8_paged_asm", lambda *args: calls.append(args)
    )
    q = torch.empty((3, 128, 300, 64), dtype=torch.float8_e4m3fn).transpose(1, 2)
    k = torch.empty((6, 16, 256, 64), dtype=torch.float8_e4m3fn)
    page_table = torch.arange(6, dtype=torch.int32).view(3, 2)

    out, lse = mha._muse_mha_fp8_paged(
        q, k, torch.empty_like(k), page_table, 400, 1.0, 1.0, 1.0, window_size=300
    )
    unit_scales = calls[0][4]
    assert out.shape == (3, 300, 128, 64)
    assert out.stride() == (128 * 300 * 64, 64, 300 * 64, 1)
    assert lse.shape == (3, 128, 300)
    assert unit_scales.numel() == 3 * 128 * 2 * 256 * 2 + 4096
    assert calls[0][7:] == (400, 0.125, 1.0, 300)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
