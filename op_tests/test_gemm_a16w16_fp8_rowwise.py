# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""fp8 GEMMs with per-token x per-channel scales through `tgemm.mm`.

Checks, on the shapes of `model_configs/muse_spark_open_mi350p_bf16_tuned_gemm.csv`:

1. correctness against `torch._scaled_mm` at every M of ``--ms``, whichever row
   or default the lookup picks;
2. the three per-channel scale layouts (``[N]``, ``[N, 1]``, ``[1, N]``) give
   one result, and per-tensor scales, which the hipBLASLt rows were not tuned
   for, a correct one;
3. on gfx950 with 128 CUs, the tuned M rows resolve to their hipBLASLt solution
   where the installed hipBLASLt runs the row's kernel at its index (else to any
   other candidate), and a lookup for 256 CUs does not see them;
4. a row whose kernel name the installed hipBLASLt does not run at its index
   falls back to the default.

``--bench`` prints BF16, `torch._scaled_mm` and `tgemm.mm` times per shape and M.
"""

import argparse
import csv
import os
import random
import sys

import torch
import torch.nn.functional as F

import aiter
from aiter import dtypes
from aiter import tuned_gemm as tg
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.test_common import run_perftest

TABLE = os.path.join(
    os.path.dirname(os.path.abspath(aiter.__file__)),
    "configs",
    "model_configs",
    "muse_spark_open_mi350p_bf16_tuned_gemm.csv",
)
SHAPES = [(4608, 8192), (4096, 8192), (8192, 4096)]
FP8 = "torch.float8_e4m3fn"
BF16 = "torch.bfloat16"


def table_rows():
    """{(N, K): {M: (libtype, solidx, kernelName)}} of the tuned table."""
    rows = {}
    with open(TABLE) as f:
        for r in csv.DictReader(f):
            rows.setdefault((int(r["N"]), int(r["K"])), {})[int(r["M"])] = (
                r["libtype"],
                int(r["solidx"]),
                r["kernelName"],
            )
    return rows


def default_ms():
    ms = list(range(1, 521))
    bounds = sorted({m for shape in table_rows().values() for m in shape})
    edges = {b + d for b in bounds for d in (-1, 0, 1) if 1 <= b + d <= 8192}
    rng = random.Random(0)
    extra = {rng.randint(521, 8192) for _ in range(40)}
    return sorted(set(ms) | {m for m in edges | extra if m > 520})


def quantize(n, k, m_max, device):
    torch.manual_seed(0)
    w = torch.randn(n, k, device=device, dtype=dtypes.bf16)
    wq, ws = aiter.pertoken_quant(w, quant_dtype=dtypes.fp8)  # ws: [N, 1]
    x = torch.randn(m_max, k, device=device, dtype=dtypes.bf16)
    xq, xs = aiter.pertoken_quant(x, quant_dtype=dtypes.fp8)  # xs: [M, 1]
    return wq, ws, xq, xs


def reference(xq, xs, wq, ws):
    return torch._scaled_mm(
        xq,
        wq.t(),
        scale_a=xs.view(-1, 1),
        scale_b=ws.view(1, -1),
        out_dtype=dtypes.bf16,
    )


def rel_err(out, ref):
    return ((out.float() - ref.float()).abs().max() / ref.float().abs().max()).item()


def lookup(m, n, k, cu_num=None):
    return tg.get_GEMM_A16W16_config(
        m, n, k, False, FP8, BF16, True, False, get_gfx_runtime(), cu_num
    )


def check_correctness(ms, tol):
    fails = 0
    for n, k in SHAPES:
        wq, ws, xq_all, xs_all = quantize(n, k, max(ms), "cuda")
        # An exact match (error 0.0) must not compare M against None.
        worst = (-1.0, 0)
        for m in ms:
            xq, xs = xq_all[:m], xs_all[:m]
            out = tg.tgemm.mm(xq, wq, otype=dtypes.bf16, scale_a=xs, scale_b=ws)
            err = rel_err(out, reference(xq, xs, wq, ws))
            worst = max(worst, (err, m))
            if not err <= tol:  # also a NaN error
                fails += 1
                print(f"FAIL N={n} K={k} M={m}: max relative error {err:.3e}")
        print(f"N={n} K={k}: {len(ms)} M, worst {worst[0]:.3e} at M={worst[1]}")
        # One result whatever the per-channel scale's layout.
        for m in (1, 8, 80, 160, 1000):
            xq, xs = xq_all[:m], xs_all[:m]
            outs = [
                tg.tgemm.mm(xq, wq, otype=dtypes.bf16, scale_a=xs, scale_b=s)
                for s in (ws, ws.view(-1), ws.view(1, -1))
            ]
            if not all(torch.equal(outs[0], o) for o in outs[1:]):
                fails += 1
                print(f"FAIL N={n} K={k} M={m}: scale_b layouts disagree")
            # Per-tensor scales must not run a kernel tuned for vector scales.
            sa, sb = xs.max().view(1), ws.max().view(1)
            out = tg.tgemm.mm(xq, wq, otype=dtypes.bf16, scale_a=sa, scale_b=sb)
            ref = torch._scaled_mm(
                xq, wq.t(), scale_a=sa, scale_b=sb, out_dtype=dtypes.bf16
            )
            err = rel_err(out, ref)
            if not err <= tol:
                fails += 1
                print(f"FAIL N={n} K={k} M={m}: per-tensor relative error {err:.3e}")
    return fails


def check_lookup():
    if get_gfx_runtime() != "gfx950" or get_cu_num() != 128:
        print(f"lookup checks skipped: {get_gfx_runtime()} with {get_cu_num()} CUs")
        return 0
    fails = 0
    for (n, k), sols in table_rows().items():
        for m, (libtype, sol, name) in sols.items():
            cfg = lookup(m, n, k)
            picked = (cfg["libtype"], int(cfg["solidx"]))
            if libtype != "hipblaslt" or tg._hipblaslt_solution_matches(sol, name):
                ok = picked == (libtype, sol)
            else:
                # The installed hipBLASLt runs another kernel at this index.
                ok = picked != (libtype, sol)
            if not ok:
                fails += 1
                print(f"FAIL N={n} K={k} M={m}: picked {cfg}, row has {libtype} {sol}")
            other = lookup(m, n, k, cu_num=256)
            if (
                libtype == "hipblaslt"
                and other.get("libtype") == "hipblaslt"
                and int(other["solidx"]) == sol
            ):
                fails += 1
                print(f"FAIL N={n} K={k} M={m}: a 256-CU lookup picked the 128-CU row")
    # A row naming another kernel than this hipBLASLt runs at its index.
    n, k = SHAPES[0]
    m = min(m for m, (lib, _, _) in table_rows()[(n, k)].items() if lib == "hipblaslt")
    real = tg.getHipblasltKernelName
    try:
        tg.getHipblasltKernelName = lambda solidx: "not-this-kernel"
        tg._hipblaslt_solution_matches.cache_clear()
        tg.get_GEMM_A16W16_config.cache_clear()
        cfg = lookup(m, n, k)
        if cfg["libtype"] == "hipblaslt":
            fails += 1
            print(f"FAIL: a row with a stale kernel name was used: {cfg}")
    finally:
        tg.getHipblasltKernelName = real
        tg._hipblaslt_solution_matches.cache_clear()
        tg.get_GEMM_A16W16_config.cache_clear()
    print(f"lookup checks: {fails} failures")
    return fails


def bench(ms):
    print("N K M | bf16 us | _scaled_mm us | tgemm.mm us | libtype solidx")
    for n, k in SHAPES:
        wq, ws, xq_all, xs_all = quantize(n, k, max(ms), "cuda")
        w = torch.randn(n, k, device="cuda", dtype=dtypes.bf16)
        x = torch.randn(max(ms), k, device="cuda", dtype=dtypes.bf16)
        for m in ms:
            xq, xs = xq_all[:m], xs_all[:m]
            _, t_bf16 = run_perftest(F.linear, x[:m], w, testGraph=True)
            _, t_ref = run_perftest(reference, xq, xs, wq, ws, testGraph=True)
            _, t_tg = run_perftest(
                tg.tgemm.mm,
                xq,
                wq,
                otype=dtypes.bf16,
                scale_a=xs,
                scale_b=ws,
                testGraph=True,
            )
            cfg = lookup(m, n, k)
            print(
                f"{n} {k} {m} | {t_bf16:.1f} | {t_ref:.1f} | {t_tg:.1f} | "
                f"{cfg['libtype']} {cfg['solidx']}"
            )


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ms", type=lambda s: [int(v) for v in s.split(",")])
    p.add_argument("--tol", type=float, default=1e-3)
    p.add_argument("--bench", action="store_true")
    args = p.parse_args()
    if args.bench:
        bench(args.ms or [8, 16, 32, 64, 80, 96, 128, 160, 256, 512, 1024, 2774])
        return 0
    fails = check_correctness(args.ms or default_ms(), args.tol) + check_lookup()
    print("PASS" if not fails else f"FAIL: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
