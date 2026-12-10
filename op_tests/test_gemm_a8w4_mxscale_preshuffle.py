# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""FlyDSL mxscale preshuffle GEMM with an MXFP8 A and an MXFP4 B (a8w4, gfx950).

A is fp8 e4m3 [M, K] row-major; B is fp4 e2m1 [N, K // 2], shuffle_weight(., (16, 16));
both carry per-1x32 e8m0 scales in the default shuffle_scale layout ("mfma_tile").
The reference dequantizes the same quantized operands to fp32. Inputs are scaled by a
power of two per (row, 32-K block), so a scale applied to the wrong row or K block
shows up in the error. Those scales make partial sums cancel along K (|ref| can be
far below sum_k |x||w|), so the per-element bound scales with that magnitude sum
rather than with |ref| alone; calc_diff is the main criterion, as in DeepGEMM.

Usage:
    python3 op_tests/test_gemm_a8w4_mxscale_preshuffle.py
    python3 op_tests/test_gemm_a8w4_mxscale_preshuffle.py -s 32,4608,5120
"""

import argparse
import itertools

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.quant import per_1x32_f4_quant, per_1x32_f8_scale_f8_quant
from aiter.ops.shuffle import shuffle_scale, shuffle_weight
from aiter.test_common import benchmark, run_perftest
from aiter.utility import fp4_utils

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx950"]
SCALE_GROUP_SIZE = 32
MFMA_TILE_1X32 = {
    "a_scale_block": "1x32",
    "b_scale_block": "1x32",
    "a_scale_layout": "mfma_tile",
    "b_scale_layout": "mfma_tile",
}
# DeepGEMM's FP8xFP4 bound (tests/generators.py): 1 - 2<x,y> / (|x|^2 + |y|^2).
CALC_DIFF_MAX = 0.01
# Per element: |out - ref| <= ELEM_RTOL * |ref| + ELEM_MAG_TOL * sum_k |x||w|. The
# first term covers the output rounding (bf16: 2^-9), the second the fp32 accumulation
# of partial sums that cancel along K.
ELEM_RTOL = 1e-2
ELEM_MAG_TOL = 1e-3
SEED = 0
# A fixed tile_k=128 tile: two K-tiles share each 256-K scale word.
FIXED_TILE = {"tile_m": 32, "tile_n": 64, "tile_k": 128}

# DeepSeek-V4.1-Flash (dim 5120) dense FP8xFP4 shapes as (N, K): the shared expert
# gate_up (4608, 5120) and down (5120, 2304); small shapes cover one or two tiles.
DEFAULT_NK = [(256, 512), (512, 1024), (4608, 5120), (5120, 2304)]
DEFAULT_M = [1, 32, 77, 256]


def calc_diff(x, y):
    x, y = x.double(), y.double()
    return (1 - 2 * (x * y).sum() / (x * x + y * y).sum()).item()


def _block_spread(rows, k):
    """A power of two in [2^-6, 2^6] per (row, 32-K block): distinct e8m0 scales."""
    e = torch.randint(-6, 7, (rows, k // SCALE_GROUP_SIZE), dtype=torch.int32)
    return torch.exp2(e.float()).repeat_interleave(SCALE_GROUP_SIZE, dim=1)


def make_operands(m, n, k):
    """(A fp8, B fp4 row-major, A e8m0 [M, K/32], B e8m0 [N, K/32]) as uint8 views."""
    x = torch.randn(m, k) * _block_spread(m, k)
    w = torch.randn(n, k) * _block_spread(n, k)
    xq, xs = per_1x32_f8_scale_f8_quant(
        x, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
    )
    wq, ws = per_1x32_f4_quant(w, quant_dtype=dtypes.fp4x2)
    return xq, wq.view(torch.uint8), xs.view(torch.uint8), ws.view(torch.uint8)


def dequant(xq, wq, xs, ws):
    """The quantized operands as fp32 [M, K] and [N, K]."""
    x = xq.to(dtypes.fp32) * fp4_utils.e8m0_to_f32(
        xs.repeat_interleave(SCALE_GROUP_SIZE, dim=1)
    )
    w = fp4_utils.mxfp4_to_f32(wq) * fp4_utils.e8m0_to_f32(
        ws.repeat_interleave(SCALE_GROUP_SIZE, dim=1)
    )
    return x, w


def run_torch(xq, wq, xs, ws):
    """fp32 reference over the quantized operands; returns fp32 (cast at compare)."""
    x, w = dequant(xq, wq, xs, ws)
    return x @ w.T


def elementwise_check(out, ref, mag):
    """(fraction of elements outside the bound, max |out - ref| / bound). NaN fails."""
    out = out.to(dtypes.fp32)
    bound = ELEM_RTOL * ref.abs() + ELEM_MAG_TOL * mag
    ratio = ((out - ref).abs() / bound).nan_to_num(nan=float("inf"))
    return (ratio > 1).float().mean().item(), ratio.max().item()


def _markdown(df):
    try:
        return df.to_markdown(index=False)
    except ImportError:  # DataFrame.to_markdown needs the optional tabulate package
        return df.to_string(index=False)


def _run(xq, wq_sh, xs_sh, ws_sh, out, tile):
    from aiter.ops.flydsl.mxscale_preshuffle_kernels import (
        flydsl_mxscale_preshuffle_gemm,
    )

    return flydsl_mxscale_preshuffle_gemm(
        xq,
        wq_sh,
        xs_sh,
        ws_sh,
        out,
        a_dtype="fp8",
        b_dtype="fp4",
        **tile,
        **MFMA_TILE_1X32,
    )


def candidate_tiles(m, n, k):
    """{name: launch params}: the heuristic tile (tile_k 256 / split-K at small M) and,
    when it fits, the fixed tile_k=128 tile."""
    from aiter.ops.flydsl.gemm_tune.flydsl_gemm_mxscale_preshuffle_common import (
        fits_shape,
        kernelInstance,
    )
    from aiter.ops.flydsl.mxscale_preshuffle_kernels import _heuristic_tile

    tiles = {}
    ki = _heuristic_tile("fp8", "fp4", m, n, k, tuple(sorted(MFMA_TILE_1X32.items())))
    assert ki is not None, f"no cataloged a8w4 mxpsh tile fits M={m} N={n} K={k}"
    tiles[ki.name] = {
        "tile_m": ki.tile_m,
        "tile_n": ki.tile_n,
        "tile_k": ki.tile_k,
        "waves_per_eu": ki.waves_per_eu,
        "xcd_swizzle": ki.xcd_swizzle,
        "split_k": ki.split_k,
    }
    fixed = kernelInstance(
        **FIXED_TILE, a_dtype="fp8", b_dtype="fp4", out_dtype="bf16", waves_per_eu=0
    )
    if fits_shape(fixed, m, n, k, **MFMA_TILE_1X32):
        tiles.setdefault(fixed.name, dict(FIXED_TILE))
    return tiles


@benchmark()
def test_gemm_a8w4_mxscale(m, n, k, dtype):
    torch.manual_seed(SEED)
    xq, wq, xs, ws = make_operands(m, n, k)
    x, w = dequant(xq, wq, xs, ws)
    ref = x @ w.T
    mag = x.abs() @ w.abs().T
    del x, w
    wq_sh = shuffle_weight(wq, layout=(16, 16))
    xs_sh = shuffle_scale(xs.view(dtypes.fp8_e8m0)).view(torch.uint8)
    ws_sh = shuffle_scale(ws.view(dtypes.fp8_e8m0)).view(torch.uint8)

    tiles = candidate_tiles(m, n, k)
    flops = 2 * m * n * k
    nbytes = m * k + n * k // 2 + m * n * dtype.itemsize
    ret = {"gfx": get_gfx_runtime()}
    for i, (name, tile) in enumerate(tiles.items()):
        # NaN-filled: an unwritten element fails the comparison.
        out = torch.full((m, n), float("nan"), dtype=dtype)
        out, us = run_perftest(_run, xq, wq_sh, xs_sh, ws_sh, out, tile)
        diff = calc_diff(out, ref)
        err, worst = elementwise_check(out, ref, mag)
        aiter.logger.info(
            "a8w4 %s M=%d N=%d K=%d: calc_diff %.3e, %.2f%% outside bound (worst %.3g)",
            name,
            m,
            n,
            k,
            diff,
            100 * err,
            worst,
        )
        assert diff < CALC_DIFF_MAX, f"{name}: calc_diff {diff:.3e}"
        assert err == 0, f"{name}: {err:.2%} of elements outside the bound"
        col = "heuristic" if i == 0 else "tile_k128"
        ret[f"{col} kernel"] = name
        ret[f"{col} us"] = us
        ret[f"{col} TFLOPS"] = flops / us / 1e6
        ret[f"{col} TB/s"] = nbytes / us / 1e6
        ret[f"{col} err"] = err
        ret[f"{col} worst/bound"] = worst
        ret[f"{col} calc_diff"] = diff
    return ret


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "FlyDSL a8w4 mxscale GEMM unsupported on %s; skipping", get_gfx_runtime()
        )
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="FlyDSL mxscale preshuffle GEMM, fp8 A x fp4 B (gfx950)",
    )
    parser.add_argument(
        "-d",
        "--dtype",
        type=dtypes.str2Dtype,
        nargs="*",
        default=[dtypes.bf16],
        help="Output dtype(s), e.g. -d bf16 fp16",
    )
    parser.add_argument(
        "-s",
        "--mnk",
        type=dtypes.str2tuple,
        nargs="*",
        default=[(m, n, k) for (n, k), m in itertools.product(DEFAULT_NK, DEFAULT_M)],
        help="M,N,K shapes, e.g. -s 32,4608,5120",
    )
    args = parser.parse_args()

    for dtype in args.dtype:
        df = [test_gemm_a8w4_mxscale(m, n, k, dtype) for m, n, k in args.mnk]
        df = pd.DataFrame(df)
        aiter.logger.info("gemm a8w4 mxscale summary (markdown):\n%s", _markdown(df))


if __name__ == "__main__":
    main()
