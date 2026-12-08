# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Dispatch-only regressions for fp8 GEMMs with per-token x per-channel scales.

Numerical acceptance and timing are in ``test_gemm_a16w16.py -t fp8_rowwise``.
This file checks only which backend and row ``tgemm.mm`` takes:

1. with an in-test table holding a real hipBLASLt fp8 solution: per-token x
   per-channel scales run the row, per-tensor scales (the kernels were tuned in
   hipBLASLt's vector scale mode) do not, a row whose kernel name the installed
   hipBLASLt does not run at its index falls back, and a lookup for another CU
   count does not see the row;
2. with a deployment's table in ``AITER_CONFIG_GEMM_BF16``: every fp8
   per-token x per-channel row for this GPU resolves to its row (or, when the
   installed hipBLASLt runs another kernel at the row's index, to another
   candidate), and is not used for per-tensor scales or another CU count.
   Without ``AITER_CONFIG_GEMM_BF16`` this part is skipped.

``AITER_CONFIG_GEMM_BF16`` replaces the default table and the ``model_configs/``
scan. A deployment that wants to keep the default rows passes the default file
and its own, separated by ``:``::

    AITER_CONFIG_GEMM_BF16=aiter/configs/bf16_tuned_gemm.csv:<table>.csv \\
        python op_tests/test_gemm_a16w16_fp8_rowwise.py
"""

import argparse
import csv
import os
import sys
from unittest import mock

import torch

import aiter
from aiter import dtypes
from aiter import tuned_gemm as tg
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime

FP8 = str(dtypes.fp8)
BF16 = str(dtypes.bf16)
M, N, K = 64, 1024, 1024


def lookup(m, n, k, cu_num=None, per_tensor_scales=False):
    cfg = tg.get_GEMM_A16W16_config(
        m,
        n,
        k,
        False,
        FP8,
        BF16,
        True,
        False,
        get_gfx_runtime(),
        cu_num,
        per_tensor_scales,
    )
    return cfg["libtype"], int(cfg["solidx"])


def operands(m, n, k):
    torch.manual_seed(0)
    xq, xs = aiter.pertoken_quant(
        torch.randn(m, k, device="cuda", dtype=dtypes.bf16), quant_dtype=dtypes.fp8
    )
    wq, ws = aiter.pertoken_quant(
        torch.randn(n, k, device="cuda", dtype=dtypes.bf16), quant_dtype=dtypes.fp8
    )
    return xq, xs, wq, ws


def dispatched(xq, wq, scale_a, scale_b):
    """(libtype, solidx) of the backend ``tgemm.mm`` runs."""
    calls = []

    def recorder(libtype, func):
        def wrapper(inp, weights, solidx, *args, **kwargs):
            calls.append((libtype, int(solidx)))
            return func(inp, weights, solidx, *args, **kwargs)

        return wrapper

    sol_map = {lib: recorder(lib, func) for lib, func in tg.solMap.items()}
    with mock.patch.dict(tg.solMap, sol_map):
        tg.tgemm.mm(xq, wq, otype=dtypes.bf16, scale_a=scale_a, scale_b=scale_b)
    return calls[-1]


def check_in_test_table():
    """Dispatch against an in-test table holding a real hipBLASLt solution."""
    fails = 0
    gfx, cu_num = get_gfx_runtime(), get_cu_num()
    xq, xs, wq, ws = operands(M, N, K)
    tg.hipb_create_extension()
    sols = aiter.hipb_findallsols(
        xq, wq.t(), out_dtype=dtypes.bf16, scaleA=xs, scaleB=ws.view(1, -1)
    )
    if not sols:
        print("in-test table: skipped, hipBLASLt has no fp8 solution for the shape")
        return 0
    sol = int(sols[0])
    name = aiter.getHipblasltKernelName(sol)
    key = (gfx, cu_num, M, N, K, False, FP8, BF16, True, False)
    cases = {
        "a row the installed hipBLASLt runs": {"kernelName": name},
        "a row naming another kernel at its index": {"kernelName": "not-this-kernel"},
    }
    for case, extra in cases.items():
        row = {"libtype": "hipblaslt", "solidx": sol, "splitK": 0, **extra}
        stale = extra["kernelName"] != name
        table = {key: row}
        with mock.patch.object(tg, "get_GEMM_A16W16_config_", lambda t=table: t):
            tg.get_GEMM_A16W16_config.cache_clear()
            tg._hipblaslt_solution_matches.cache_clear()
            try:
                expect = ("torch", 0) if stale else ("hipblaslt", sol)
                checks = {
                    "per-token x per-channel": (
                        dispatched(xq, wq, xs, ws),
                        expect,
                    ),
                    "per-tensor": (
                        dispatched(xq, wq, xs.max().view(1), ws.max().view(1)),
                        ("torch", 0),
                    ),
                    "another CU count": (
                        lookup(M, N, K, cu_num=cu_num + 1),
                        ("torch", 0),
                    ),
                }
            finally:
                tg.get_GEMM_A16W16_config.cache_clear()
                tg._hipblaslt_solution_matches.cache_clear()
        for what, (got, want) in checks.items():
            if got != want:
                fails += 1
                print(f"FAIL in-test table, {case}, {what}: ran {got}, expected {want}")
    print(f"in-test table (hipBLASLt solution {sol}): {fails} failures")
    return fails


def deployment_rows():
    """fp8 per-token x per-channel rows for this GPU in AITER_CONFIG_GEMM_BF16."""
    paths = [p for p in os.environ["AITER_CONFIG_GEMM_BF16"].split(os.pathsep) if p]
    gfx, cu_num = get_gfx_runtime(), str(get_cu_num())
    rows = {}
    for path in paths:
        with open(path) as f:
            for r in csv.DictReader(f):
                if (r.get("gfx"), r["cu_num"], r["dtype"], r["outdtype"]) != (
                    gfx,
                    cu_num,
                    FP8,
                    BF16,
                ) or r["scaleAB"] != "True":
                    continue
                if r["bias"] != "False" or r["bpreshuffle"] != "False":
                    continue
                key = (int(r["M"]), int(r["N"]), int(r["K"]))
                rows[key] = (r["libtype"], int(r["solidx"]), r["kernelName"])
    return rows


def check_deployment_table():
    if not os.environ.get("AITER_CONFIG_GEMM_BF16"):
        print(
            "deployment table: skipped, AITER_CONFIG_GEMM_BF16 is not set "
            "(pass the default table and yours, separated by ':')"
        )
        return 0
    rows = deployment_rows()
    if not rows:
        print(
            f"deployment table: skipped, no fp8 per-token x per-channel rows for "
            f"{get_gfx_runtime()} with {get_cu_num()} CUs in AITER_CONFIG_GEMM_BF16"
        )
        return 0
    fails = 0
    other_cu = get_cu_num() + 1
    for (m, n, k), (libtype, sol, name) in sorted(rows.items()):
        row = (libtype, sol)
        usable = libtype != "hipblaslt" or tg._hipblaslt_solution_matches(sol, name)
        picked = lookup(m, n, k)
        if (picked == row) != usable:
            fails += 1
            print(f"FAIL N={n} K={k} M={m}: picked {picked}, row has {row}")
        if libtype != "hipblaslt":
            continue
        for what, got in (
            ("per-tensor scales", lookup(m, n, k, per_tensor_scales=True)),
            (f"{other_cu} CUs", lookup(m, n, k, cu_num=other_cu)),
        ):
            if got == row:
                fails += 1
                print(f"FAIL N={n} K={k} M={m}: a lookup for {what} picked {row}")
    print(f"deployment table ({len(rows)} rows): {fails} failures")
    return fails


def main():
    # No options: an argument such as the former --bench is an error, not a pass.
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    fails = check_in_test_table() + check_deployment_table()
    print("PASS" if not fails else f"FAIL: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
