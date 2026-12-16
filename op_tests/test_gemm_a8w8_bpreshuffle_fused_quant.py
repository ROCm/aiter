# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import sys

import pandas as pd
import pytest
import torch

import aiter
from aiter import dtypes, get_gfx
from aiter.ops.shuffle import shuffle_weight
from aiter.test_common import benchmark, run_perftest

# DeepSeek-V4.1-Flash TP4 decode projections (N, K): wqkv_a, wo_b, wq_b, the
# indexer's wq_b; then a spread of the other instantiated K.
SHAPES = [
    (1792, 5120),
    (5120, 2048),
    (8192, 1280),
    (4096, 1280),
    (512, 512),
    (4096, 768),
    (2048, 1024),
    (1024, 1536),
    (7168, 2560),
    (3072, 3072),
    (512, 3584),
    (4096, 4096),
    (6144, 6144),
    (2048, 7168),
    (1024, 8192),
]


def make_case(n, k, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randn((n, k), generator=g, device="cuda") * 0.02
    wq, w_scale = aiter.pertoken_quant(w, quant_dtype=dtypes.fp8)
    x = torch.randn((1, k), generator=g, device="cuda")
    # a few large channels, as decode activations have
    x[0, torch.randint(0, k, (8,), generator=g, device="cuda")] *= 40
    return x.to(dtypes.bf16), wq, shuffle_weight(wq, layout=(16, 16)), w_scale


def unfused(x, weight, w_scale):
    x_q, x_scale = aiter.per_token_quant_hip(x, quant_dtype=dtypes.fp8)
    return aiter.gemm_a8w8_bpreshuffle(x_q, weight, x_scale, w_scale, dtype=dtypes.bf16)


@benchmark()
def run_case(n, k, seed=0):
    x, wq, weight, w_scale = make_case(n, k, seed)
    assert aiter.gemm_a8w8_bpreshuffle_fused_quant_supported(x, weight)
    x_q_ref, x_scale_ref = aiter.per_token_quant_hip(x, quant_dtype=dtypes.fp8)
    y_ref = aiter.gemm_a8w8_bpreshuffle(
        x_q_ref, weight, x_scale_ref, w_scale, dtype=dtypes.bf16
    )
    x_q = torch.empty((1, k), dtype=dtypes.fp8, device="cuda")
    x_scale = torch.empty((1, 1), dtype=dtypes.fp32, device="cuda")
    y = aiter.gemm_a8w8_bpreshuffle_fused_quant(
        x, weight, w_scale, x_q=x_q, x_scale=x_scale
    )

    quant_bits = torch.equal(x_q.view(torch.uint8), x_q_ref.view(torch.uint8))
    scale_bits = torch.equal(x_scale.view(-1), x_scale_ref.view(-1))
    exact = (x_q_ref.float().double() * x_scale_ref.double()) @ (
        wq.float().double() * w_scale.double()
    ).T
    err = (y.double() - exact).abs().max().item()
    err_ref = (y_ref.double() - exact).abs().max().item()
    diff = (y.view(torch.int16) != y_ref.view(torch.int16)).sum().item()

    _, us_ref = run_perftest(unfused, x, weight, w_scale)
    _, us = run_perftest(aiter.gemm_a8w8_bpreshuffle_fused_quant, x, weight, w_scale)
    return {
        "quant_bits": quant_bits and scale_bits,
        "diff_outputs": f"{diff}/{n}",
        "max_err": err,
        "max_err_unfused": err_ref,
        "us_unfused": us_ref,
        "us_fused": us,
        "speedup": us_ref / us,
    }


def check(row):
    assert row["quant_bits"], "x_q / x_scale differ from per_token_quant_hip"
    assert row["max_err"] <= 2 * row["max_err_unfused"] + 1e-6, row


requires_gfx942 = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx() != "gfx942",
    reason="gemm_a8w8_bpreshuffle_fused_quant runs on gfx942",
)


@requires_gfx942
@pytest.mark.parametrize("n,k", SHAPES)
def test_fused_quant_matches_unfused(n, k):
    check(run_case(n, k))


@requires_gfx942
def test_refuses_what_it_cannot_run():
    x, _, weight, _ = make_case(1792, 5120)
    supported = aiter.gemm_a8w8_bpreshuffle_fused_quant_supported
    assert not supported(torch.cat([x, x]), weight)  # two tokens
    assert not supported(x.float(), weight)
    assert not supported(x[:, :4608], weight[:, :4608].contiguous())  # K = 4608
    assert not supported(x, weight[:1784])  # N % 16 != 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="One-launch per-token FP8 quant + GEMV vs per_token_quant_hip"
        " + gemm_a8w8_bpreshuffle (gfx942)",
    )
    parser.add_argument(
        "-nk",
        type=dtypes.str2tuple,
        nargs="*",
        default=None,
        help="N,K shapes, e.g. -nk 1792,5120 5120,2048 (default: built-in list)",
    )
    args = parser.parse_args()
    if not torch.cuda.is_available() or get_gfx() != "gfx942":
        print("[skip] gemm_a8w8_bpreshuffle_fused_quant runs on gfx942 only")
        sys.exit(0)
    rows = []
    for n, k in args.nk or SHAPES:
        row = run_case(n, k)
        check(row)
        rows.append(row)
    print(pd.DataFrame(rows).to_markdown(index=False))
