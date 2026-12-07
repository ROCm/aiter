# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU test: the packed BN64 XCD remap (``xcd_remap_linear``) is a bijection with g-id runs per XCD."""

import pytest

from aiter.ops.flydsl.kernels.fmha_gfx950.pipeline import xcd_remap_linear


def _select(cond, a, b):
    return a if cond else b


@pytest.mark.parametrize("group", [1, 2, 4, 8, 16, 3 * 4, 8 * 16])
def test_bijection(group):
    for n in range(1, 2001):
        out = [xcd_remap_linear(i, n, group, _select) for i in range(n)]
        assert sorted(out) == list(range(n)), (n, group)
        # Full windows: XCD k (lin % 8) runs logical ids base + k * group + [0, group).
        w = 8 * group
        for i in range(n // w * w):
            assert out[i] // group % 8 == i % 8
