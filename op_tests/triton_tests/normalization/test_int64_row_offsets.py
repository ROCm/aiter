# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import gc

import pytest
import torch

import aiter.ops.triton.normalization.rmsnorm as rmsnorm_mod
from aiter.ops.triton.normalization.fused_add_rmsnorm_pad import fused_add_rmsnorm_pad
from aiter.ops.triton.normalization.rmsnorm import rms_norm, rmsnorm2d_fwd_with_add
from aiter.ops.triton.softmax import softmax
from aiter.ops.triton.utils._triton.arch_info import get_arch


def _require_vram(need_bytes: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("GPU required")
    gc.collect()
    torch.cuda.empty_cache()
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < need_bytes:
        pytest.skip(f"Requires >= {need_bytes / 1e9:.1f} GB free VRAM")


def test_softmax_int64_row_offsets_past_2gb():
    """16K prefill logits [16384, 151936] crosses 2^31 elements at row 14,135."""
    n_rows, n_cols = 16384, 151936
    _require_vram(n_rows * n_cols * 2 * 3)
    cross_row = 2**31 // n_cols
    x = torch.zeros((n_rows, n_cols), device="cuda", dtype=torch.bfloat16)
    gen = torch.Generator(device="cuda").manual_seed(0)
    x[cross_row:] = torch.randn(
        (n_rows - cross_row, n_cols), device="cuda", generator=gen, dtype=torch.bfloat16
    )
    y = softmax(x)
    y_ref = softmax(x[cross_row:].contiguous())
    torch.testing.assert_close(y[cross_row:], y_ref, atol=0, rtol=0)


@pytest.mark.parametrize("n_rows,n_cols", [(262208, 8192), (52480, 40960)])
def test_rmsnorm_int64_row_offsets_past_2gb(
    monkeypatch: pytest.MonkeyPatch, n_rows: int, n_cols: int
):
    """Verify both non-blocked (n_cols=8192) and blocked (n_cols=40960) Triton RMSNorm past 2^31."""
    _require_vram(n_rows * n_cols * 2 * 3)
    # Force the Triton kernel even on gfx1250 where default dispatch selects Gluon.
    monkeypatch.setattr(
        rmsnorm_mod, "_use_gluon_rmsnorm", lambda *args, **kwargs: False
    )
    cross_row = 2**31 // n_cols
    x = torch.zeros((n_rows, n_cols), device="cuda", dtype=torch.bfloat16)
    gen = torch.Generator(device="cuda").manual_seed(1)
    x[cross_row:] = torch.randn(
        (n_rows - cross_row, n_cols), device="cuda", generator=gen, dtype=torch.bfloat16
    )
    w = torch.randn((n_cols,), device="cuda", generator=gen, dtype=torch.bfloat16)
    y = rms_norm(x, w, 1e-6)
    y_ref = rms_norm(x[cross_row:].contiguous(), w, 1e-6)
    torch.testing.assert_close(y[cross_row:], y_ref, atol=0, rtol=0)


def test_rmsnorm_gluon_int64_row_offsets_past_2gb():
    """Verify gfx1250 Gluon RMSNorm store offsets past 2^31 elements."""
    if get_arch() != "gfx1250":
        pytest.skip("Gluon RMSNorm kernel is gfx1250-only")
    n_rows, n_cols = 262208, 8192
    _require_vram(n_rows * n_cols * 2 * 3)
    cross_row = 2**31 // n_cols
    x = torch.zeros((n_rows, n_cols), device="cuda", dtype=torch.bfloat16)
    gen = torch.Generator(device="cuda").manual_seed(11)
    x[cross_row:] = torch.randn(
        (n_rows - cross_row, n_cols), device="cuda", generator=gen, dtype=torch.bfloat16
    )
    w = torch.randn((n_cols,), device="cuda", generator=gen, dtype=torch.bfloat16)
    assert rmsnorm_mod._use_gluon_rmsnorm(x, w)
    y = rms_norm(x, w, 1e-6)
    y_ref = rms_norm(x[cross_row:].contiguous(), w, 1e-6)
    torch.testing.assert_close(y[cross_row:], y_ref, atol=0, rtol=0)


def test_fused_add_rmsnorm_and_pad_int64_row_offsets_past_2gb():
    """Verify fused_add_rmsnorm and Triton fused_add_rmsnorm_pad past 2^31 element offsets."""
    n_rows, n_cols = 262208, 8192
    _require_vram(n_rows * n_cols * 2 * 5)
    cross_row = 2**31 // n_cols
    gen = torch.Generator(device="cuda").manual_seed(2)
    x = torch.zeros((n_rows, n_cols), device="cuda", dtype=torch.bfloat16)
    res = torch.zeros((n_rows, n_cols), device="cuda", dtype=torch.bfloat16)
    x[cross_row:] = torch.randn(
        (n_rows - cross_row, n_cols), device="cuda", generator=gen, dtype=torch.bfloat16
    )
    res[cross_row:] = torch.randn(
        (n_rows - cross_row, n_cols), device="cuda", generator=gen, dtype=torch.bfloat16
    )
    w = torch.randn((n_cols,), device="cuda", generator=gen, dtype=torch.bfloat16)

    out = torch.empty_like(x)
    res_out = torch.empty_like(x)
    rmsnorm2d_fwd_with_add(out, x, res, res_out, w, 1e-6)
    out_ref = torch.empty_like(x[cross_row:])
    res_out_ref = torch.empty_like(x[cross_row:])
    rmsnorm2d_fwd_with_add(
        out_ref,
        x[cross_row:].contiguous(),
        res[cross_row:].contiguous(),
        res_out_ref,
        w,
        1e-6,
    )
    torch.testing.assert_close(out[cross_row:], out_ref, atol=0, rtol=0)
    torch.testing.assert_close(res_out[cross_row:], res_out_ref, atol=0, rtol=0)

    del out, res_out, res
    pad_y = fused_add_rmsnorm_pad(x, w, 1e-6, backend="triton")
    pad_ref = fused_add_rmsnorm_pad(
        x[cross_row:].contiguous(), w, 1e-6, backend="triton"
    )
    torch.testing.assert_close(pad_y[cross_row:], pad_ref, atol=0, rtol=0)
