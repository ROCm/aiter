# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""gemm_a8w8_blockscale_large_m gives the bits of the default CK or Triton kernel."""

import itertools
import os
import sys
from unittest import mock

import torch

import aiter
from aiter.jit.core import AITER_CONFIGS
from aiter.jit.utils.chip_info import get_cu_num
from aiter.jit.utils.chip_info import get_gfx_runtime as get_gfx
from aiter.ops import gemm_op_a8w8 as g
from aiter.ops.asm import gemm_a8w8_blockscale_large_m as large
from aiter.utility import dtypes

KINDS = ("randn", "range", "zero", "special")
MN_CK = ((300, 768), (513, 1088), (1111, 7168))
MN_TRITON = ((2048, 2368), (2500, 7168), (4097, 1024))
MN = MN_CK + MN_TRITON
KS = (512, 768, 1024, 1152, 2048)
PADDED = ("range", "special")


def quant_rows(x):
    m, k = x.shape
    xb = x.view(m, k // 128, 128)
    s = xb.abs().amax(-1).clamp_min(1e-10) / torch.finfo(dtypes.fp8).max
    q = (xb / s.unsqueeze(-1)).to(dtypes.fp8).view(m, k)
    return q, s.to(dtypes.fp32)


def make(m, n, k, kind, seed):
    torch.manual_seed(seed)
    x = torch.randn(m, k)
    if kind == "range":
        x = x * torch.exp2(torch.randint(-10, 11, (m, k)).float())
    elif kind == "zero":
        x[:] = 0
    xq, xs = quant_rows(x)
    w = (torch.randn(n, k) * 0.05).to(dtypes.fp8)
    ws = torch.rand(-(-n // 128), k // 128) * 0.01 + 0.005
    if kind == "special":
        nan = float("nan")
        xq[torch.randint(m, (3,)), torch.randint(k, (3,))] = nan
        w[torch.randint(n, (3,)), torch.randint(k, (3,))] = nan
        xs[1::7] *= 2.0**-120
        xs[2::7] *= 2.0**-140
        xs[3::7] *= 2.0**120
        xs[4, 1], xs[5, 2] = float("inf"), nan
    return xq, w, xs, ws


def pad_rows(w):
    n, k = w.shape
    wide = torch.full((n, k + 256), float("nan")).to(w.dtype)
    wide[:, :k] = w
    return wide[:, :k]


def reference(*args):
    keep = g.gemm_a8w8_blockscale_large_m
    g.gemm_a8w8_blockscale_large_m = lambda *a: None
    try:
        return aiter.gemm_a8w8_blockscale(*args, dtypes.bf16)
    finally:
        g.gemm_a8w8_blockscale_large_m = keep


def through_public_entry(args, ran):
    get = large.get_function

    def spy(co, name, dev):
        ran.add(name)
        return get(co, name, dev)

    with mock.patch.object(large, "get_function", spy):
        return aiter.gemm_a8w8_blockscale(*args, dtypes.bf16)


def bits_differ_outside_nan(a, b):
    bits = a.view(torch.int16) != b.view(torch.int16)
    return int((bits & ~(a.isnan() & b.isnan())).sum())


def untuned(m, n, k):
    table = AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_FILE
    return g.get_CKGEMM_config(m, n, k, table) is None


def main():
    if get_gfx() != "gfx942" or get_cu_num() != large._CUS:
        print("SKIP: gemm_a8w8_blockscale_large_m is built for MI300X (304 CUs) only")
        return 0
    torch.set_default_device("cuda")
    fails, tiles, ran = 0, large._TILES, set()
    used_tiles = [t for t in tiles if (t.m, t.n) not in large._SLOWER_TILES]
    ck = large._CK_FALLBACK
    large._CK_FALLBACK = ck._replace(round_us=1e9)

    for (m, n), k, kind in itertools.product(MN, KS, KINDS):
        if not untuned(m, n, k):
            continue
        args = make(m, n, k, kind, m + n + k)
        ref = reference(*args)
        if kind in PADDED:
            args = (args[0], pad_rows(args[1]), *args[2:])
        for tile in used_tiles:
            large._TILES = (tile,)
            large.large_m_plan.cache_clear()
            plan = large.large_m_plan(m, n, k, m >= 2048)
            if plan is None:
                continue
            got = through_public_entry(args, ran)
            d = bits_differ_outside_nan(got, ref)
            fails += d != 0
            if d:
                print(
                    f"FAIL M={m} N={n} K={k} {kind} {plan.symbol}: {d} elements differ"
                )
    large._TILES, large._CK_FALLBACK = tiles, ck
    large.large_m_plan.cache_clear()
    want = len(used_tiles) * 3 * 2
    fails += len(ran) != want
    print(f"{len(ran)} of {want} kernels ran, {fails} failures")

    args = make(1024, 4096, 1024, "randn", 1)
    xq, w, xs, ws = args
    inside = {
        "1024 x 4096 x 1024": args,
        "padded weight rows": (xq, pad_rows(w), xs, ws),
    }
    for name, good in inside.items():
        used = large.gemm_a8w8_blockscale_large_m(*good, False) is not None
        fails += not used
        print(f"{'ok' if used else 'FAIL'} new kernel for: {name}")
    outside = {
        "fewer than 128 rows": make(80, 32768, 512, "randn", 2),
        "K not a multiple of 384 or 512": make(1024, 4096, 640, "randn", 3),
        "N not a multiple of 64": make(1024, 4128, 1024, "randn", 4),
        "more than 32768 rows": make(32784, 768, 512, "randn", 5),
        "N below 768": make(8192, 704, 1024, "randn", 5),
        "64 x 64 tile": make(1024, 2048, 1024, "randn", 5),
        "64 x 64 tile, N = 768": make(1617, 768, 512, "randn", 5),
        "K = 384": make(1024, 4096, 384, "randn", 5),
        "K = 2688": make(1024, 4096, 2688, "randn", 5),
        "fast on CK": make(2047, 1664, 512, "randn", 5),
        "too close to CK": make(257, 15680, 1024, "randn", 5),
        "transposed scale": (xq, w, xs.t().contiguous().t(), ws),
        "strided input": (xq.repeat_interleave(2, 0)[::2], w, xs, ws),
        "weight stored by column": (xq, w.t().contiguous().t(), xs, ws),
    }
    outside["FlyDSL AOT dry run"] = args
    for name, bad in outside.items():
        env = {"COMPILE_ONLY": "1"} if bad is args else {}
        with mock.patch.dict(os.environ, env):
            used = large.gemm_a8w8_blockscale_large_m(*bad, False) is not None
        fails += used
        print(f"{'FAIL' if used else 'ok'} default kernel for: {name}")

    print(f"{'PASSED' if fails == 0 else 'FAILED'} fails={fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
