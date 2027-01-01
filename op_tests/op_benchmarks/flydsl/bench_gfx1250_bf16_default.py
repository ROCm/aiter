# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL default against Triton's default config for untuned gfx1250 BF16 GEMMs.

On gfx1250, ``tuned_gemm`` gives a BF16 GEMM without a tuned row and without a gluon
``GEMM-A16W16-N={N}-K={K}.json`` the fixed FlyDSL config of
``_gfx1250_flydsl_default_kernel`` inside its M, N and K limits; elsewhere Triton runs
its ``DEFAULT.json`` config. This times both through ``tgemm.mm`` on the shapes those
limits were chosen from, so that they can be checked again after FlyDSL or
``DEFAULT.json`` changes.

Shapes: every (N, K, bias, output dtype) of the BF16 untuned CSVs with N >= 4096,
K >= 512, no gluon (N, K) config and no gfx1250 tuned row, at each M of ``--m``. Each
shape runs the two backends alternately (FlyDSL, Triton, Triton, FlyDSL) for
``--rounds`` rounds, and a time is the median. Each output is checked against FP32.
A shape is skipped at an M where FlyDSL cannot write all of C.

Run on one 256-CU gfx1250 GPU:
    python op_tests/op_benchmarks/flydsl/bench_gfx1250_bf16_default.py
    python op_tests/op_benchmarks/flydsl/bench_gfx1250_bf16_default.py --m 1536 2048 --csv out.csv
    python op_tests/op_benchmarks/flydsl/bench_gfx1250_bf16_default.py --list
"""

import argparse
import glob
import math
import os
import statistics

import pandas as pd
import torch

import aiter.tuned_gemm as tuned
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.ops.triton.utils.config_utils import resolve_config_dir
from aiter.test_common import run_perftest

BF16 = torch.bfloat16
OUT_DTYPES = {str(torch.bfloat16): torch.bfloat16, str(torch.float32): torch.float32}
M_VALUES = [512, 640, 1000, 1536, 2048, 3000, 4096, 6000, 8192, 12288, 16384]


def flydsl_kernel(m, n, k, bias, otype):
    """The FlyDSL default's kernel for this shape, also at an M that the limits leave to Triton."""
    # The tile depends only on whether M > 768, and M = 4097 is inside the limits.
    probe = 4097 if 1024 < m <= 4096 else max(m, 512)
    return tuned._gfx1250_flydsl_default_kernel(probe, n, k, bias, BF16, otype)


def shapes():
    configs = os.path.join(os.path.dirname(tuned.__file__), "configs")
    files = [f"{configs}/bf16_untuned_gemm.csv"]
    files += sorted(glob.glob(f"{configs}/model_configs/*bf16_untuned_gemm*.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df[
        (df["dtype"] == str(BF16))
        & df["outdtype"].isin(OUT_DTYPES)
        & (df["N"] >= 4096)
        & (df["K"] >= 512)
        & ~df["scaleAB"].astype(bool)
        & ~df["bpreshuffle"].astype(bool)
    ]
    gluon_dir = resolve_config_dir(
        "gemm", "GEMM-A16W16", backend="gluon", arch="gfx1250", cu_num=256
    )
    tuned_keys = {
        (key[3], key[4], bool(key[5]), key[7])
        for key in tuned.get_GEMM_A16W16_config_()
        if isinstance(key, tuple) and key[0] == "gfx1250" and key[1] == 256
    }
    out = []
    for n, k, bias, otype in sorted(
        {(int(r.N), int(r.K), bool(r.bias), r.outdtype) for r in df.itertuples()}
    ):
        if os.path.isfile(f"{gluon_dir}/GEMM-A16W16-N={n}-K={k}.json"):
            continue
        if (n, k, bias, otype) in tuned_keys:
            continue
        if flydsl_kernel(4097, n, k, bias, OUT_DTYPES[otype]) is None:
            continue
        out.append((n, k, bias, OUT_DTYPES[otype]))
    return out


def run(x, w, b, otype):
    return tuned.tgemm.mm(x, w, b, otype=otype)


def measure(m, n, k, bias, otype, rounds, warmup, iters):
    torch.manual_seed(0)
    x = torch.randn(m, k, dtype=BF16, device="cuda")
    w = torch.randn(n, k, dtype=BF16, device="cuda") * 0.05
    b = torch.randn(n, dtype=BF16, device="cuda") if bias else None
    ref = x.float() @ w.float().T + (b.float() if bias else 0)
    name = flydsl_kernel(m, n, k, bias, otype)
    rule = tuned._gfx1250_flydsl_default_kernel
    arms = {"flydsl": (lambda *_: name), "triton": (lambda *_: None)}
    times = {arm: [] for arm in arms}
    errors = {}
    try:
        for _ in range(rounds):
            for arm in ("flydsl", "triton", "triton", "flydsl"):
                tuned._gfx1250_flydsl_default_kernel = arms[arm]
                tuned.get_GEMM_A16W16_config.cache_clear()
                config = tuned.get_GEMM_A16W16_config(
                    m, n, k, bias, str(BF16), str(otype)
                )
                assert config["libtype"] == arm, (m, n, k, bias, otype, config)
                if arm not in errors:
                    diff = run(x, w, b, otype).float() - ref
                    errors[arm] = float(diff.norm() / ref.norm())
                _, us = run_perftest(
                    run, x, w, b, otype, num_warmup=warmup, num_iters=iters
                )
                times[arm].append(float(us))
    finally:
        tuned._gfx1250_flydsl_default_kernel = rule
        tuned.get_GEMM_A16W16_config.cache_clear()
    picked = rule(m, n, k, bias, BF16, otype) is not None
    flydsl = statistics.median(times["flydsl"])
    triton = statistics.median(times["triton"])
    return flydsl, triton, errors["flydsl"], errors["triton"], picked


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--m", type=int, nargs="+", default=M_VALUES)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--warmup", type=int, default=25)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--csv", help="also write one row per shape and M to this file")
    p.add_argument("--list", action="store_true", help="print the shapes and exit")
    args = p.parse_args()

    cases = shapes()
    if args.list:
        for n, k, bias, otype in cases:
            print(n, k, bias, str(otype).split(".")[-1])
        print(f"{len(cases)} shapes")
        return
    gfx, cu = get_gfx_runtime(), get_cu_num()
    if (gfx, cu) != ("gfx1250", 256):
        raise SystemExit(f"needs a 256-CU gfx1250, this device is {gfx} with {cu} CUs")

    rows = []
    print(
        "M | shapes | default picks FlyDSL | FlyDSL / Triton, geomean (range) | "
        "FlyDSL slower | max rel L2"
    )
    for m in args.m:
        ratios, picked, worst = [], 0, 0.0
        for n, k, bias, otype in cases:
            name = flydsl_kernel(m, n, k, bias, otype)
            if not tuned._gfx1250_flydsl_c_fits(m, n, name):
                continue
            f, t, ef, et, pick = measure(
                m, n, k, bias, otype, args.rounds, args.warmup, args.iters
            )
            ratios.append(f / t)
            picked += pick
            worst = max(worst, ef, et)
            rows.append((m, n, k, bias, str(otype), pick, f, t, f / t, ef, et))
            torch.cuda.empty_cache()
        if not ratios:
            continue
        geomean = math.exp(statistics.fmean(math.log(r) for r in ratios))
        slower = sum(r > 1.0 for r in ratios)
        print(
            f"{m} | {len(ratios)} | {picked} | {geomean:.3f} ({min(ratios):.3f}-{max(ratios):.3f}) | "
            f"{slower} | {worst:.2e}",
            flush=True,
        )
    if args.csv:
        columns = ["M", "N", "K", "bias", "outdtype", "default_picks_flydsl"]
        columns += ["flydsl_us", "triton_us", "flydsl_over_triton"]
        columns += ["flydsl_rel_l2", "triton_rel_l2"]
        pd.DataFrame(rows, columns=columns).to_csv(args.csv, index=False)


if __name__ == "__main__":
    main()
