# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""gemm_a16w16_large_nk on small integers, which add up exactly in FP32 in any order."""

import torch
import torch.nn.functional as F

import aiter
from aiter import dtypes
from aiter.ops.asm.gemm_a16w16_large_nk import (
    _KERNELS,
    gemm_a16w16_large_nk,
    gemm_a16w16_large_nk_supports,
)


def integers(low, high, *shape):
    return torch.randint(low, high, shape, dtype=dtypes.bf16, device="cuda")


def test_large_nk():
    if not gemm_a16w16_large_nk_supports(1, 7168, 12288):
        aiter.logger.info("gemm_a16w16_large_nk skipped: needs gfx942 with 304 CUs")
        return
    for (n, k), kernels in _KERNELS.items():
        w = integers(-15, 16, n, k)
        for m in sorted({row for c in kernels for row in (c.first_row, c.last_row)}):
            x = integers(-20, 20, m, k)
            want = F.linear(x.float(), w.float()).to(dtypes.bf16)
            padded = torch.full((m + 2, n), 7.0, dtype=dtypes.bf16, device="cuda")
            gemm_a16w16_large_nk(x, w, out=padded[1:-1])
            assert torch.equal(padded[1:-1], want), f"wrong at {(m, n, k)}"
            assert (padded[[0, -1]] == 7).all(), f"wrote past the end at {(m, n, k)}"
        aiter.logger.info("gemm_a16w16_large_nk N=%s K=%s: exact", n, k)


def test_refuses():
    if not gemm_a16w16_large_nk_supports(1, 7168, 12288):
        return
    for m, n, k in ((0, 7168, 12288), (17, 7168, 12288), (1, 49376, 7168)):
        assert not gemm_a16w16_large_nk_supports(m, n, k)
    assert not gemm_a16w16_large_nk_supports(1, 12288, 7168)
    x, w = integers(-2, 3, 3, 2 * 12288), integers(-2, 3, 7168, 12288)
    for bad in (x[:, ::2], x[:, :12288].float(), x[:, 1:12289], x[:, :12287]):
        try:
            gemm_a16w16_large_nk(bad, w)
        except ValueError:
            continue
        raise AssertionError(f"took x {tuple(bad.shape)} {bad.dtype}")


if __name__ == "__main__":
    test_large_nk()
    test_refuses()
