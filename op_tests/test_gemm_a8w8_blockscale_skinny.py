# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""gemm_a8w8_blockscale_skinny: the same bits as the default blockscale route for the listed (N, K, M)."""
import itertools
import sys

import torch

import aiter
from aiter.ops import gemm_op_a8w8 as g
from aiter.ops.custom import gemm_a8w8_blockscale_skinny
from aiter.utility import dtypes

torch.set_default_device("cuda")


def quant_rows(x):
    m, k = x.shape
    xb = x.view(m, k // 128, 128)
    s = xb.abs().amax(-1).clamp_min(1e-10) / torch.finfo(dtypes.fp8).max
    q = (xb / s.unsqueeze(-1)).to(dtypes.fp8).view(m, k)
    return q, s.to(dtypes.fp32)


def make(m, n, k, kind, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, k, generator=gen)
    if kind == "range":
        x = x * torch.exp2(torch.randint(-10, 11, (m, k), generator=gen).float())
    elif kind == "onebig":
        x[m // 2] *= 1000.0
    elif kind == "zero":
        x[:] = 0
    xq, xs = quant_rows(x)
    w = (torch.randn(n, k, generator=gen) * 0.05).to(dtypes.fp8)
    ws = torch.rand(n // 128, k // 128, generator=gen) * 0.01 + 0.005
    return xq, w, xs, ws


def reference(xq, w, xs, ws):
    keep = g._blockscale_skinny_eligible
    g._blockscale_skinny_eligible = lambda *a, **kw: False
    try:
        return aiter.gemm_a8w8_blockscale(xq, w, xs, ws, dtypes.bf16)
    finally:
        g._blockscale_skinny_eligible = keep


def main():
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx942":
        print("SKIP: gemm_a8w8_blockscale_skinny is built for gfx942 only")
        return 0
    cells = [
        (n, k, m, kind)
        for (n, k), m_max in g.BLOCKSCALE_SKINNY_NKM.items()
        for m, kind in itertools.product(range(1, m_max + 1), ("randn", "range", "onebig", "zero"))
    ]
    fails = 0
    for n, k, m, kind in cells:
        xq, w, xs, ws = make(m, n, k, kind, 1000 * m + n)
        ref = reference(xq, w, xs, ws).view(torch.int16)
        y = torch.empty(m, n, dtype=dtypes.bf16)
        gemm_a8w8_blockscale_skinny(xq, w, xs, ws, y)
        entry = aiter.gemm_a8w8_blockscale(xq, w, xs, ws, dtypes.bf16)
        for name, out in (("op", y), ("entry", entry)):
            diff = int((out.view(torch.int16) != ref).sum())
            if diff:
                fails += 1
                print(f"FAIL {name} N={n} K={k} M={m} {kind}: {diff} of {m * n} outputs differ")
            else:
                print(f"ok {name} N={n} K={k} M={m} {kind}")
    outside = []
    for (n, k), m_max in g.BLOCKSCALE_SKINNY_NKM.items():
        for m, nn, kk in ((m_max + 1, n, k), (4, n + 128, k), (4, n, k + 128)):
            xq, w, xs, ws = make(m, nn, kk, "randn", 7 + m)
            outside.append(g._blockscale_skinny_eligible(xq, w, xs, ws, dtypes.bf16))
        xq, w, xs, ws = make(4, n, k, "randn", 10)
        outside.append(g._blockscale_skinny_eligible(xq, w, xs, ws, dtypes.fp16))
        outside.append(g._blockscale_skinny_eligible(xq, w, xs.t().contiguous().t(), ws, dtypes.bf16))
        xq, w, xs, ws = make(4, n, k + 128, "randn", 11)
        try:
            gemm_a8w8_blockscale_skinny(xq, w, xs, ws, torch.empty(4, n, dtype=dtypes.bf16))
            torch.cuda.synchronize()
            outside.append(True)
        except RuntimeError:
            outside.append(False)
    if any(outside):
        fails += 1
        print(f"FAIL route or op outside the table: {outside}")
    else:
        print(f"ok route outside the table and op rejects K + 128: {len(outside)} checks")
    print(f"{len(cells) * 2 + 1 - fails} passed, {fails} failed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
