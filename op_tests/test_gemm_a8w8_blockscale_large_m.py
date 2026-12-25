# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""gemm_a8w8_blockscale_large_m against PyTorch and the kernels it replaces."""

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

KS = (384, 512, 768, 1024)
CK_V3 = (
    "a8w8_blockscale_1x128x128_256x128x128x128_16x16_32x32_2x2"
    "_8x32x1_8x32x1_1x32x1x8_8_1x1_intrawave_v3"
)
FLYDSL = "flydsl_blockscale_8w_2x4lds_pf1_256x256x128_F8_F8_B16_ps0"
CK_ROW = {"libtype": "ck", "splitK": 0, "us": 1.0, "kernelName": CK_V3}
FLYDSL_ROW = {"libtype": "flydsl", "splitK": 0, "us": 1.0, "kernelName": FLYDSL}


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


def torch_reference(xq, w, xs, ws):
    x = xq.float() * xs.repeat_interleave(128, 1)
    ws = ws.repeat_interleave(128, 0)[: w.shape[0]].repeat_interleave(128, 1)
    return x @ (w.float() * ws).T


def far_from_torch(y, args):
    ref = torch_reference(*args)
    limit = 2.0**-7 * ref.abs() + 1e-4 * ref.abs().max()
    return int(((y.float() - ref).abs() > limit).sum())


def bits_differ_outside_nan(a, b):
    bits = a.view(torch.int16) != b.view(torch.int16)
    return int((bits & ~(a.isnan() & b.isnan())).sum())


def untuned(m, n, k):
    table = AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_FILE
    return g.get_CKGEMM_config(m, n, k, table) is None


def tuned_as(row, m, n, k):
    listed = {"ck_v3": {}, "flydsl": {}}
    if kind := large._tuned_kind(row):
        listed[kind] = {(n, k): (m,)}
    large._plan.cache_clear()
    return (
        mock.patch.object(large, "_FASTER_THAN_TUNED", listed),
        mock.patch.object(g, "get_CKGEMM_config", lambda *a: row),
    )


def compare(name, args, plan_args, tile, ran, padded=False, finite=True):
    (m, k), n = args[0].shape, args[1].shape[0]
    ref, tiles = reference(*args), large._TILES
    large._TILES = (tile,)
    large._plan.cache_clear()
    plan = large._plan(m, n, k, *plan_args)
    if plan is None:
        print(f"FAIL {name} M={m} N={n} K={k} {tile[:2]}: not covered")
    else:
        weight = pad_rows(args[1]) if padded else args[1]
        got = aiter.gemm_a8w8_blockscale(args[0], weight, *args[2:], dtypes.bf16)
        bits = bits_differ_outside_nan(got, ref)
        far = far_from_torch(got, args) if finite else 0
        ran.add(plan.symbol)
        if bits or far:
            print(
                f"FAIL {name} {plan.symbol}: {bits} bits differ, {far} far from torch"
            )
    large._TILES = tiles
    large._plan.cache_clear()
    return int(plan is None or bits > 0 or far > 0)


def check_kernels():
    fails, ran, ck = 0, set(), large._CK_FALLBACK
    large._CK_FALLBACK = ck._replace(round_us=1e9)
    for tile, k in itertools.product(large._TILES, KS):
        for m, n in ((300, 896), (2500, 1152)):
            assert untuned(m, n, k)
            args = make(m, n, k, "randn", m + n + k)
            fails += compare("untuned", args, (m >= 2048,), tile, ran)
    for kind in ("range", "zero", "special"):
        args = make(300, 896, 512, kind, 1)
        tile, finite = large._TILES[0], kind != "special"
        fails += compare(kind, args, (False,), tile, ran, kind != "zero", finite)
    large._CK_FALLBACK = ck
    cases = [(CK_ROW, tile, k) for tile in large._TILES for k in KS]
    for row, tile, k in cases + [(FLYDSL_ROW, large._TILES[0], 512)]:
        listed, tuned = tuned_as(row, 300, 896, k)
        with listed, tuned:
            args = make(300, 896, k, "randn", k)
            plan_args = (False, large._tuned_kind(row))
            fails += compare(row["libtype"], args, plan_args, tile, ran)
    want = len(large._TILES) * len(KS) * 3
    print(f"{len(ran)} of {want} kernels ran, {fails} failures")
    return fails + (len(ran) != want)


def main():
    if get_gfx() != "gfx942" or get_cu_num() != large._CUS:
        print("SKIP: gemm_a8w8_blockscale_large_m is built for MI300X (304 CUs) only")
        return 0
    torch.set_default_device("cuda")
    fails = check_kernels()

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
        "faster with CK": make(384, 384, 7168, "randn", 5),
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

    row, m, n, k = CK_ROW, 1024, 4096, 1024
    v1 = row["kernelName"].replace("intrawave_v3", "intrawave_v1")
    rows = {
        "listed shape with a CK v3 row": (row, m, True),
        "listed shape with a FlyDSL row": (FLYDSL_ROW, m, True),
        "shape that is not listed": (row, m + 1, False),
        "row with split K": ({**row, "splitK": 2}, m, False),
        "CK v1 row": ({**row, "kernelName": v1}, m, False),
    }
    for name, (row, listed_m, want_new) in rows.items():
        listed, tuned = tuned_as(row, listed_m, n, k)
        with listed, tuned:
            used = large.gemm_a8w8_blockscale_large_m(*args, False, row) is not None
        fails += used != want_new
        ok = "ok" if used == want_new else "FAIL"
        print(f"{ok} {'new' if want_new else 'tuned'} kernel for: {name}")
    large._plan.cache_clear()
    args = make(1536, 4096, 1536, "randn", 6)
    for row in (CK_ROW, FLYDSL_ROW):
        used = large.gemm_a8w8_blockscale_large_m(*args, False, row) is not None
        fails += used
        ok, kind = "FAIL" if used else "ok", row["libtype"]
        print(f"{ok} tuned {kind} kernel for: 1536 x 4096 x 1536")

    print(f"{'PASSED' if fails == 0 else 'FAILED'} fails={fails}")
    return 1 if fails else 0


def test_large_m():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
