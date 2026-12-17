# SPDX-License-Identifier: MIT
"""gemm_a8w8_blockscale_small_m: the bits of the CK blockscale route (its instance without split-K), and deterministic."""
import itertools
import sys

import torch

import aiter
from aiter.jit.core import AITER_CONFIGS
from aiter.jit.utils.chip_info import get_gfx_runtime as get_gfx
from aiter.ops import gemm_op_a8w8 as g
from aiter.ops.custom import gemm_a8w8_blockscale_small_m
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
    ws = torch.rand((n + 127) // 128, k // 128, generator=gen) * 0.01 + 0.005
    return xq, w, xs, ws


def ck_split(xq, w):
    (m, k), n = xq.shape, w.shape[0]
    cfg = g.get_CKGEMM_config(m, n, k, AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_FILE)
    return cfg if cfg is not None and cfg["libtype"] == "ck" and int(cfg["splitK"]) > 0 else None


def reference(xq, w, xs, ws):
    cfg = ck_split(xq, w)
    if cfg is not None:
        y = torch.empty(xq.shape[0], w.shape[0], dtype=dtypes.bf16)
        return g.gemm_a8w8_blockscale_ck(xq, w, xs, ws, y, splitK=0, kernelName=cfg["kernelName"])
    keep = g._blockscale_small_m_eligible
    g._blockscale_small_m_eligible = lambda *a, **kw: False
    try:
        return aiter.gemm_a8w8_blockscale(xq, w, xs, ws, dtypes.bf16)
    finally:
        g._blockscale_small_m_eligible = keep


def main():
    if get_gfx() != "gfx942":
        print("SKIP: gemm_a8w8_blockscale_small_m is built for gfx942 only")
        return 0
    fails = 0
    cases = [(nk, m) for nk, (lo, hi) in g.BLOCKSCALE_SMALL_M_NK.items() for m in range(lo, hi + 1)]
    for ((n, k), m), kind in itertools.product(cases, ("randn", "range", "onebig", "zero")):
        xq, w, xs, ws = make(m, n, k, kind, 1000 * m + n)
        assert g._blockscale_small_m_eligible(xq, w, xs, ws, dtypes.bf16), (m, n, k, kind)
        out = aiter.gemm_a8w8_blockscale(xq, w, xs, ws, dtypes.bf16)
        ref = reference(xq, w, xs, ws)
        direct = torch.empty(m, n, dtype=dtypes.bf16)
        gemm_a8w8_blockscale_small_m(xq, w, xs, ws, direct)
        torch.cuda.synchronize()
        diff = (out.view(torch.int16) != ref.view(torch.int16)).sum().item()
        ddiff = (direct.view(torch.int16) != out.view(torch.int16)).sum().item()
        ok = diff == 0 and ddiff == 0
        fails += not ok
        print(f"{'ok' if ok else 'FAIL'} M={m} N={n} K={k} {kind} diff={diff} direct_diff={ddiff}")

    reruns, split_cases = 0, 0
    for (n, k), m in cases:
        xq, w, xs, ws = make(m, n, k, "randn", 5)
        if ck_split(xq, w) is None:
            continue
        split_cases += 1
        first = aiter.gemm_a8w8_blockscale(xq, w, xs, ws, dtypes.bf16).view(torch.int16).clone()
        for _ in range(4):
            again = aiter.gemm_a8w8_blockscale(xq, w, xs, ws, dtypes.bf16).view(torch.int16)
            reruns += int(not torch.equal(again, first))
    fails += reruns > 0
    print(f"{'ok' if reruns == 0 else 'FAIL'} same bits on rerun, {split_cases} cases where CK splits K: {reruns} differ")

    outside = []
    for (n, k), (lo, hi) in g.BLOCKSCALE_SMALL_M_NK.items():
        for m in (lo - 1, hi + 1):
            if m >= 1:
                xq, w, xs, ws = make(m, n, k, "randn", 7)
                outside.append(g._blockscale_small_m_eligible(xq, w, xs, ws, dtypes.bf16))
    n, k = next(iter(g.BLOCKSCALE_SMALL_M_NK))
    xq, w, xs, ws = make(4, n + 128, k, "randn", 8)
    outside.append(g._blockscale_small_m_eligible(xq, w, xs, ws, dtypes.bf16))
    xq, w, xs, ws = make(4, n, k + 128, "randn", 9)
    outside.append(g._blockscale_small_m_eligible(xq, w, xs, ws, dtypes.bf16))
    xq, w, xs, ws = make(4, n, k, "randn", 10)
    outside.append(g._blockscale_small_m_eligible(xq, w, xs, ws, dtypes.fp16))
    outside.append(g._blockscale_small_m_eligible(xq, w, xs.t().contiguous().t(), ws, dtypes.bf16))
    ok = not any(outside)
    fails += not ok
    print(f"{'ok' if ok else 'FAIL'} route outside the table: {outside}")

    xq, w, xs, ws = make(4, n, k + 128, "randn", 11)
    try:
        gemm_a8w8_blockscale_small_m(xq, w, xs, ws, torch.empty(4, n, dtype=dtypes.bf16))
        torch.cuda.synchronize()
        refused = False
    except RuntimeError:
        refused = True
    fails += not refused
    print(f"{'ok' if refused else 'FAIL'} op rejects K={k + 128}")

    print(f"{'PASSED' if fails == 0 else 'FAILED'} fails={fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
