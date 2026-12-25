# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
from unittest import mock

import torch
import torch.nn.functional as F

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime as get_gfx
from aiter.ops.asm import gemm_a16w16_large_m as large

# The smallest (m, n, k) of each of the 12 kernels.
CELLS = (
    (3072, 6144, 1536),
    (16384, 2880, 1024),
    (18432, 1024, 5120),
    (16384, 2880, 512),
    (65536, 2880, 512),
    (6144, 2880, 2048),
    (65536, 3584, 512),
    (2048, 8080, 7168),
    (3072, 6144, 2048),
    (10776, 8080, 7168),
    (14080, 16384, 512),
    (16384, 4096, 512),
)


def check(x, w, name):
    assert large.gemm_a16w16_large_m_supports(x, w), (x.shape, w.shape)
    out = large.gemm_a16w16_large_m(x, w)
    same = torch.equal(out.view(torch.int16), F.linear(x, w).view(torch.int16))
    assert same, f"{(*x.shape, *w.shape)} {name}: bits differ from F.linear"


def test_large_m():
    if get_gfx() != "gfx942":
        return
    linear = F.linear

    def other_order(x, w):
        return linear(x.flip(1), w.flip(1))

    for m, n, k in CELLS:
        w = torch.randn(n, k, dtype=dtypes.bf16, device="cuda")
        w[1, 7], w[2, 9], w[3] = float("-inf"), float("nan"), 0.0
        rows = large.gemm_a16w16_large_m_load(w)
        assert m in rows, f"{(n, k)}: only {rows} match F.linear"
        x = torch.randn(m, k, dtype=dtypes.bf16, device="cuda")
        check(x, w, "normal")
        aiter.logger.info("large m M=%s N=%s K=%s: exact", m, n, k)

    check(x * torch.exp2(torch.randint_like(x, -10, 11)), w, "wide")
    x[0, 3], x[-1, 5] = float("nan"), float("inf")
    check(x, w, "nan/inf")
    assert not large.gemm_a16w16_large_m_supports(x[:7], w)
    assert not large.gemm_a16w16_large_m_supports(x[:, :-16], w[:, :-16])
    with (
        mock.patch.object(large, "_loaded", {}),
        mock.patch.object(large.F, "linear", other_order),
    ):
        assert not large.gemm_a16w16_large_m_load(w)


if __name__ == "__main__":
    test_large_m()
