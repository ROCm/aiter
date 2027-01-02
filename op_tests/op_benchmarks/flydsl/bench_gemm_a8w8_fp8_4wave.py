# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Times of the 8-wave and the 4-wave FP8 a8w8 GEMMs on the same operands (gfx950).

python op_tests/op_benchmarks/flydsl/bench_gemm_a8w8_fp8_4wave.py [-m M ...] [-n N] [-k K]
"""

import argparse

import torch

import aiter
from aiter.jit.utils.chip_info import (
    get_cdna4_num_xcds,
    get_cu_num,
    get_gfx_runtime,
)
from aiter.ops.flydsl.gemm_a8w8_bpreshuffle_4wave import (
    gemm_a8w8_4wave,
    make_4wave_kernel_name,
)
from aiter.ops.flydsl.gemm_a8w8_bpreshuffle_8wave import flydsl_8wave_gemm_a8
from aiter.ops.gemm_op_a8w8 import gemm_a8w8_bpreshuffle_flydsl_preset
from aiter.test_common import run_perftest


def arms(m, n, k):
    """Launches of each kernel on one random weight. The kernels for a preshuffled one take
    it as it is too: its values do not change the time."""
    fp8 = torch.float8_e4m3fn
    x, w = (torch.randn(r, k, device="cuda").mul(64).to(fp8) for r in (m, n))
    xs = torch.full((m, 1), 1e-2, device="cuda")
    ws = torch.full((1, n), 1e-2, device="cuda")
    out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    half = torch.empty((m, n // 2), dtype=torch.bfloat16, device="cuda")

    def four(num_cu):
        name = make_4wave_kernel_name(
            K=k, num_cu=num_cu, num_xcds=get_cdna4_num_xcds(), fp8=True
        )
        config = {"kernelName": name}
        return gemm_a8w8_bpreshuffle_flydsl_preset(x, w, xs, ws, out, config)

    # A persistent kernel needs an even number of K128 tiles.
    num_cu = get_cu_num() if k // 128 % 2 == 0 else 0
    best = "4 waves, persistent" if num_cu else "4 waves"

    def then_silu_and_mul():
        four(num_cu)
        aiter.silu_and_mul(half, out)

    return {
        "8 waves": lambda: flydsl_8wave_gemm_a8(x, w, xs, ws, out, 256, 256),
        "4 waves": lambda: four(0),
        best: lambda: four(num_cu),
        f"{best}, then silu_and_mul": then_silu_and_mul,
        "4 waves, row-major weight": lambda: gemm_a8w8_4wave(x, w, xs, ws, out),
        "4 waves, row-major weight, SwiGLU": lambda: gemm_a8w8_4wave(
            x, w, xs, ws, half, swiglu=True
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-m", type=int, nargs="+", default=[2048, 4116, 8192])
    parser.add_argument("-n", type=int, default=18432)
    parser.add_argument("-k", type=int, default=3072)
    args = parser.parse_args()
    if get_gfx_runtime() != "gfx950":
        raise SystemExit("needs gfx950")
    for m in args.m:
        for label, call in arms(m, args.n, args.k).items():
            _, us = run_perftest(call, num_warmup=20, num_iters=200)
            print(f"M {m} N {args.n} K {args.k} {label}: {us:.1f} us")


if __name__ == "__main__":
    main()
