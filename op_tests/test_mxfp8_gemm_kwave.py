# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""K-wave MXFP8 decode GEMM (aiter.ops.flydsl.gemm_a8w8_mxfp8_kwave), gfx950.

Each workgroup splits K over its waves and sums them in LDS (no split-K workspace or
reduce launch); A and both e8m0 scales are read row-major, a 32x32 w_scale as is. The test
runs the kernel through the gfx950 mxfp8 dispatcher with an injected kernelName (no tuned
CSV involved) against an fp32 dequant reference, with per-row / per-block distinct scales,
ragged M (rows past the tile), odd row / column tile counts, 1, 2 and 3 K-waves, and a NaN-
filled output so an unstored tile fails. The 1x32 form of a 32x32 w_scale must give the
same bits. Candidates beside it: the dispatcher's heuristic mxpsh tile (no kernelName).
"""

import argparse
import itertools

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.shuffle import shuffle_weight
from aiter.test_common import benchmark, checkAllclose, run_perftest

SUPPORTED_GFX = ["gfx950"]


def run_torch(x, x_scale, w, w_scale32):
    """fp32 dequant reference: x [M, K] fp8 + [M, K/32] e8m0; w [N, K] fp8 (unshuffled) +
    32x32 e8m0 [N/32, K/32]. Also returns sum_k |x w| per element, the scale of the
    fp32 accumulation error (any summation order)."""
    xs = torch.pow(2.0, x_scale.view(torch.uint8).float() - 127).repeat_interleave(
        32, 1
    )
    ws = torch.pow(2.0, w_scale32.view(torch.uint8).float() - 127)
    ws = ws.repeat_interleave(32, 0).repeat_interleave(32, 1)
    xf, wf = x.float() * xs, w.float() * ws
    return xf @ wf.t(), xf.abs() @ wf.abs().t()


def _operands(m, n, k, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(m, k, device="cuda", generator=g) * 2).to(dtypes.fp8)
    w = (torch.randn(n, k, device="cuda", generator=g) * 2).to(dtypes.fp8)
    # distinct scales per row / 32x32 block: a scale applied to the wrong row or K block
    # moves the result by a power of two
    xs = torch.randint(
        122, 133, (m, k // 32), dtype=torch.uint8, device="cuda", generator=g
    )
    ws32 = torch.randint(
        122, 133, (n // 32, k // 32), dtype=torch.uint8, device="cuda", generator=g
    )
    return x, xs.view(dtypes.fp8_e8m0), w, ws32.view(dtypes.fp8_e8m0)


@benchmark()
def test_kwave(m, n, k, tile, w_scale_block):
    from aiter.ops.flydsl.gemm_a8w8_mxfp8_kwave import (
        make_mxfp8_kwave_kernel_name,
        parse_mxfp8_kwave_kernel_name,
    )
    from aiter.ops.flydsl.mxscale_preshuffle_kernels import run_gemm_a8w8_mxfp8_gfx950

    bm, bn, kw, d = tile
    name = make_mxfp8_kwave_kernel_name(bm, bn, kw, d)
    assert parse_mxfp8_kwave_kernel_name(name) == {
        "block_m": bm,
        "block_n": bn,
        "k_waves": kw,
        "depth": d,
    }
    x, xs, w, ws32 = _operands(m, n, k)
    wsh = shuffle_weight(w, layout=(16, 16))
    ws = (
        ws32
        if w_scale_block == "32x32"
        else ws32.view(torch.uint8)
        .repeat_interleave(32, 0)
        .contiguous()
        .view(dtypes.fp8_e8m0)
    )
    ref, absref = run_torch(x, xs, w, ws32)

    outs = {}

    def call(kname):
        out = torch.full((m, n), float("nan"), dtype=dtypes.bf16, device="cuda")
        outs[kname] = out
        return lambda: run_gemm_a8w8_mxfp8_gfx950(
            x, wsh, xs, ws, out, kname, w_scale_block
        )

    candidates = {"kwave": call(name), "mxpsh_heuristic": call(None)}
    flops = 2 * m * n * k
    nbytes = m * k + n * k + m * n * 2
    ret = {"gfx": get_gfx_runtime(), "kernel": name}
    for cname, fn in candidates.items():
        _, us = run_perftest(fn, num_iters=20, num_warmup=3)
        out = outs[name if cname == "kwave" else None]
        assert not torch.isnan(out).any(), f"{cname}: unwritten output elements"
        # per element: the bf16 rounding of the output (2^-8 relative) plus 5e-5 of
        # sum |x w| for the fp32 summation order and fp8 products (the mxpsh / bmm
        # kernels measured up to 1.6e-5 at K 2048, this one the same); a scale on the
        # wrong row / block is off by a power of two
        err = checkAllclose(
            ref / absref,
            out.to(dtypes.fp32) / absref,
            rtol=2**-8,
            atol=5e-5,
            msg=f"{cname}: {m}x{n}x{k}",
        )
        assert err == 0, f"{cname}: {err:.2%} of elements outside rtol/atol"
        ret[f"{cname} us"] = us
        ret[f"{cname} TFLOPS"] = flops / us / 1e6
        ret[f"{cname} TB/s"] = nbytes / us / 1e6
        ret[f"{cname} err"] = err
    if w_scale_block == "1x32":
        # the 1x32 form of the 32x32 scale goes through the shuffled-scale path: same sums
        out32 = torch.full((m, n), float("nan"), dtype=dtypes.bf16, device="cuda")
        run_gemm_a8w8_mxfp8_gfx950(x, wsh, xs, ws32, out32, name, "32x32")
        assert torch.equal(
            out32.view(torch.int16), outs[name].view(torch.int16)
        ), "1x32 != 32x32"
    return ret


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "K-wave MXFP8 GEMM unsupported on %s; skipping", get_gfx_runtime()
        )
        return
    from aiter.ops.flydsl.gemm_a8w8_mxfp8_kwave import fits_shape

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter, description=__doc__
    )
    parser.add_argument(
        "-s",
        "--mnk",
        type=dtypes.str2tuple,
        nargs="*",
        # DSv4.1 decode: wo_b, gate_up, wq_b; ragged M (250, 17) and K split 3 ways (2304)
        default=[
            (288, 5120, 8192),
            (250, 5120, 8192),
            (17, 5120, 8192),
            (288, 4608, 5120),
            (240, 5120, 2304),
            (64, 32768, 1280),
        ],
        help="M,N,K (e.g. -s 288,5120,8192)",
    )
    parser.add_argument(
        "-t",
        "--tile",
        type=dtypes.str2tuple,
        nargs="*",
        # block_m, block_n, K-waves, A-ring depth: odd 16-row (80, 112) / 16-column (80)
        # tile counts, 1-3 K-waves; a tile that does not fit a shape is skipped
        default=[(96, 64, 2, 3), (80, 80, 2, 3), (112, 64, 3, 2), (32, 128, 1, 3)],
        help="block_m,block_n,k_waves,depth",
    )
    parser.add_argument(
        "-w", "--w_scale_block", type=str, nargs="*", default=["32x32", "1x32"]
    )
    args = parser.parse_args()

    rows = []
    for wsb, (m, n, k), tile in itertools.product(
        args.w_scale_block, args.mnk, args.tile
    ):
        cfg = {
            "block_m": tile[0],
            "block_n": tile[1],
            "k_waves": tile[2],
            "depth": tile[3],
        }
        if not fits_shape(m, n, k, cfg):
            continue  # the configuration cannot run this shape (K split / tile / LDS)
        rows.append(test_kwave(m, n, k, tuple(tile), wsb))
    assert rows, "no (shape, tile) pair fits"
    df = pd.DataFrame(rows)
    aiter.logger.info(
        "K-wave MXFP8 GEMM summary (markdown):\n%s", df.to_markdown(index=False)
    )


if __name__ == "__main__":
    main()
