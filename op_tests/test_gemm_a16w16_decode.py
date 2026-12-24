# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
from unittest import mock

import torch
import torch.nn.functional as F

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime as get_gfx
from aiter.ops.asm import gemm_a16w16_decode as decode


def check(x, w, name):
    assert decode.gemm_a16w16_decode_supports(x, w), (x.shape, w.shape)
    out = decode.gemm_a16w16_decode(x, w)
    same = torch.equal(out.view(torch.int16), F.linear(x, w).view(torch.int16))
    assert same, f"{(*x.shape, *w.shape)} {name}: bits differ from F.linear"


def test_decode_rows():
    """gemm_a16w16_decode gives the bits of F.linear, or does not take the call."""
    if get_gfx() != "gfx942":
        return
    linear = F.linear

    def other_order(x, w):
        return linear(x.flip(1), w.flip(1))

    for n, k in ((6144, 3072), (3072, 6144)):
        w = torch.randn(n, k, dtype=dtypes.bf16, device="cuda")
        w[1, 7], w[2, 9], w[3] = float("-inf"), float("nan"), 0.0
        rows = decode.gemm_a16w16_decode_load(w)
        assert rows, f"{(n, k)}: no row count matches F.linear"
        for m in rows:
            check(torch.randn(m, k, dtype=dtypes.bf16, device="cuda"), w, "normal")
        aiter.logger.info("decode rows N=%s K=%s: M %s exact", n, k, rows)

    x = torch.randn(rows[0], k, dtype=dtypes.bf16, device="cuda")
    check(x * torch.exp2(torch.randint_like(x, -10, 11)), w, "wide")
    x[0, 3], x[-1, 5] = float("nan"), float("inf")
    check(x, w, "nan/inf")
    assert not decode.gemm_a16w16_decode_supports(x[:7], w)
    assert not decode.gemm_a16w16_decode_supports(x[:, :-16], w[:, :-16])
    with (
        mock.patch.object(decode, "_loaded", {}),
        mock.patch.object(decode.F, "linear", other_order),
    ):
        assert not decode.gemm_a16w16_decode_load(w)


if __name__ == "__main__":
    test_decode_rows()
