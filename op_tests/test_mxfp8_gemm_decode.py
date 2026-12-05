# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Decode MXFP8 GEMM (aiter.ops.flydsl.gemm_a8w8_mxfp8_decode), gfx950: a tuned backend of
``gemm_a8w8_blockscale``'s mxscale path on its operands (row-major fp8 A and 1x32 e8m0 scales,
``shuffle_weight(.., (16, 16))`` W, bf16 out).

- Against the fp32 product of the dequantized operands, elementwise (one bf16 rounding plus the
  fp32 summation order), for the MiniMax-M3.1 TP4 QKV (N 2560 x K 6144) and o_proj (N 6144 x
  K 2048) tiles: odd / even row and column tile counts, 1-4 K-waves, both W cache policies, a
  ragged M (rows past M read zero and are not stored).
- Bitwise repeatable (the K-waves are summed in wave order), and the same bytes through
  ``run_gemm_a8w8_mxfp8_gfx950`` (the dispatch of a tuned row's kernelName).
"""

import argparse

import pandas as pd
import pytest
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.gemm_a8w8_mxfp8_decode import (
    fits_shape,
    make_kernel_name,
    parse_kernel_name,
    run_gemm_a8w8_mxfp8_decode,
)
from aiter.ops.quant import per_group_quant_hip
from aiter.ops.shuffle import shuffle_weight
from aiter.test_common import benchmark, checkAllclose, run_perftest

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx_runtime() != "gfx950",
    reason="gfx950 only",
)

# (N, K, M, tile_m, tile_n, K-waves, W cache policy)
CASES = [
    (2560, 6144, 150, 64, 32, 4, 2),
    (2560, 6144, 288, 96, 32, 4, 2),
    (2560, 6144, 384, 64, 64, 3, 2),
    (2560, 6144, 449, 64, 80, 3, 0),
    (6144, 2048, 33, 48, 32, 1, 2),
    (6144, 2048, 64, 32, 48, 1, 2),
    (6144, 2048, 70, 80, 32, 1, 2),
    (6144, 2048, 128, 64, 48, 1, 2),
    (6144, 2048, 160, 80, 48, 4, 2),
    (6144, 2048, 256, 64, 96, 2, 2),
    (6144, 2048, 300, 80, 96, 4, 2),
    (6144, 2048, 500, 128, 96, 2, 2),
    (6144, 2048, 8, 16, 32, 2, 2),
]


def operands(m, n, k, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=g) * 2
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16, generator=g) * 0.05
    q = {"quant_dtype": dtypes.fp8, "group_size": 32, "scale_type": dtypes.fp8_e8m0}
    xq, xs = per_group_quant_hip(x, **q)
    wq, ws = per_group_quant_hip(w, **q)
    return xq, xs, shuffle_weight(wq, layout=(16, 16)), ws, wq


def run_torch(xq, xs, wq, ws):
    def deq(c, s):
        return c.float() * torch.exp2(
            s.view(torch.uint8).float() - 127
        ).repeat_interleave(32, dim=1)

    return deq(xq, xs) @ deq(wq, ws).t()


@pytest.mark.parametrize("n,k,m,tm,tn,kw,cm", CASES)
def test_decode(n, k, m, tm, tn, kw, cm):
    name = make_kernel_name(tm, tn, kw, cm)
    assert fits_shape(parse_kernel_name(name), m, n, k), name
    xq, xs, wsh, ws, wq = operands(m, n, k, seed=m)
    # rows past M must stay untouched: a NaN sentinel tail
    buf = torch.full((m + 3, n), float("nan"), dtype=torch.bfloat16, device="cuda")
    y = run_gemm_a8w8_mxfp8_decode(xq, wsh, xs, ws, buf[:m], name)
    assert torch.isnan(buf[m:]).all(), f"{name}: rows past M written"
    for _ in range(20):  # a register race would show as an occasional mismatch
        y2 = run_gemm_a8w8_mxfp8_decode(xq, wsh, xs, ws, torch.empty_like(y), name)
        assert torch.equal(y.view(torch.int16), y2.view(torch.int16)), name
    from aiter.ops.flydsl.mxscale_preshuffle_kernels import run_gemm_a8w8_mxfp8_gfx950

    y3 = run_gemm_a8w8_mxfp8_gfx950(xq, wsh, xs, ws, torch.empty_like(y), name)
    assert torch.equal(y.view(torch.int16), y3.view(torch.int16)), f"{name}: dispatch"
    ref = run_torch(xq, xs, wq, ws)
    bad = checkAllclose(ref, y.float(), rtol=1e-2, atol=5e-2, printLog=False)
    assert bad == 0, f"{name}: {bad:.2%} of the elements outside tolerance"
    assert ((y.float() - ref).norm() / ref.norm()).item() < 4e-3, name


def test_fits_shape():
    cfg = parse_kernel_name(make_kernel_name(64, 48, 3, 2))
    assert not fits_shape(cfg, 64, 6144, 2048)  # 16 K steps do not split in 3
    assert not fits_shape(
        parse_kernel_name(make_kernel_name(64, 80, 1, 2)), 64, 6144, 2048
    )
    assert parse_kernel_name("flydsl_mxfp8_8w_256x256x128_F8_F8_B16_4x4") is None


@benchmark()
def bench_decode(n, k, m, tm, tn, kw, cm):
    """The decode tile against the batched GEMM's heuristic pick (the untuned mxscale path)."""
    from aiter.ops.flydsl.batched_gemm_a8w8 import run_bmm_a8w8_mxfp8

    xq, xs, wsh, ws, wq = operands(m, n, k)
    name = make_kernel_name(tm, tn, kw, cm)

    def bmm(xq, wsh, xs, ws, out):
        run_bmm_a8w8_mxfp8(
            xq.view(m, 1, k),
            wsh.view(1, n, k),
            xs.view(m, 1, -1),
            ws.view(1, n, -1),
            out.view(m, 1, n),
        )
        return out

    def dec(xq, wsh, xs, ws, out):
        return run_gemm_a8w8_mxfp8_decode(xq, wsh, xs, ws, out, name)

    ref = run_torch(xq, xs, wq, ws)
    flops, nbytes = 2 * m * n * k, m * k + n * k + (m + n) * k // 32 + m * n * 2
    ret = {}
    for cand, fn in (("bmm", bmm), ("decode", dec)):
        out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
        y, us = run_perftest(fn, xq, wsh, xs, ws, out)
        ret[f"{cand} us"] = us
        ret[f"{cand} TFLOPS"] = flops / us / 1e6
        ret[f"{cand} TB/s"] = nbytes / us / 1e6
        ret[f"{cand} err"] = checkAllclose(
            ref, y.float(), rtol=1e-2, atol=5e-2, msg=f"{cand} {name} M={m}"
        )
        assert ret[f"{cand} err"] == 0, f"{cand} {name} M={m} outside tolerance"
    return ret


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bench", action="store_true", help="also time each case vs bmm")
    args = ap.parse_args()
    rc = pytest.main([__file__, "-q", "-x"])
    if rc or not args.bench or get_gfx_runtime() != "gfx950":
        raise SystemExit(rc)
    df = pd.DataFrame([bench_decode(*c) for c in CASES])
    aiter.logger.info("mxfp8 decode GEMM summary:\n%s", df.to_markdown(index=False))


if __name__ == "__main__":
    main()
