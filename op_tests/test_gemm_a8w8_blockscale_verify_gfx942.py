# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import itertools

import aiter
import pandas as pd
import torch
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.gemm_a8w8_blockscale_verify_gfx942 import (
    gemm_a8w8_blockscale_verify_gfx942,
    stream_k_workspace,
)
from aiter.test_common import benchmark, run_perftest

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx942"]  # the kernel's MFMA and AGPR code is gfx942's

# Gemma 4 31B's six linear projections (N, K) with online FP8 blockscale weights, and the route each takes at
# M 66-192 on MI300X (splits, stream-K grid): splits 0 is stream-K over that many workgroups. o on the sliding
# layers (5376, 8192) is measured too: CK is faster there at these M.
ROUTES = {
    (43008, 5376): (0, 288),  # gate_up
    (16384, 5376): (0, 256),  # qkv, sliding layers
    (20480, 5376): (1, 0),  # qkv, global layers
    (5376, 21504): (7, 0),  # down
    (5376, 16384): (7, 0),  # o, global layers
    (5376, 8192): (0, 0),  # o, sliding layers
}
# vLLM pads FP8 weight rows whose K is a multiple of 512 bytes by 256 bytes on ROCm: a [N, K] view, stride K + 256
PADDED_K = (8192, 16384, 21504)


def _quant(t, block_rows):
    """Blockwise FP8 of a [R, K] tensor: 1 x 128 groups (activations) or 128 x 128 blocks (weights)."""
    r, k = t.shape
    b = t.float().view(r // block_rows, block_rows, k // 128, 128)
    s = b.abs().amax(dim=(1, 3), keepdim=True).clamp(min=1e-12) / torch.finfo(dtypes.fp8).max
    return (b / s).to(dtypes.fp8).view(r, k), s.view(r // block_rows, k // 128).contiguous()


def _operands(m, n, k, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randn(n, k, generator=g) * 0.02
    w[:, torch.randint(0, k, (8,), generator=g)] *= 20  # a few outlier input channels
    wq, ws = _quant(w, 128)
    if k in PADDED_K:
        wq = torch.nn.functional.pad(wq, (0, 256))[..., :-256]
    xq, xs = _quant(torch.randn(m, k, generator=g), 1)
    return xq, wq, xs, ws


def run_torch(xq, wq, xs, ws):
    n = wq.shape[0]
    xd = xq.float() * xs.repeat_interleave(128, dim=1)
    wd = wq.float() * ws.repeat_interleave(128, 0)[:n].repeat_interleave(128, 1)
    return xd @ wd.t()


def _rel(y, ref):
    return ((y.float() - ref).norm() / ref.norm()).item()


@benchmark()
def test_gemm_a8w8_blockscale_verify(m, n, k):
    xq, wq, xs, ws = _operands(m, n, k, seed=m + n + k)
    ref = run_torch(xq, wq, xs, ws)
    splits, grid = ROUTES[(n, k)]
    stream_k_workspace(xq.device, grid or torch.cuda.get_device_properties(0).multi_processor_count, 192, n)

    def ck():
        return aiter.gemm_a8w8_blockscale(xq, wq, xs, ws, dtypes.bf16)

    def hip(s, g):
        return lambda: gemm_a8w8_blockscale_verify_gfx942(xq, wq, xs, ws, dtypes.bf16, splits=s, grid=g)

    candidates = {"ck": ck, "hip": hip(splits, grid), "hip one pass": hip(1, 0), "hip stream-K/CU": hip(0, 0)}
    wbytes = n * k + m * k + m * n * 2
    ret = {"gfx": get_gfx_runtime(), "route": f"splits {splits} grid {grid}"}
    outs = {}
    for name, fn in candidates.items():
        got, us = run_perftest(fn)
        assert got.shape == (m, n) and torch.isfinite(got.float()).all(), name
        outs[name] = got.clone()
        ret[f"{name} us"] = us
        ret[f"{name} TB/s"] = wbytes / us / 1e6
        ret[f"{name} rel err"] = _rel(got, ref)
    cnt = stream_k_workspace(xq.device, 1, 33, n)[1]
    torch.cuda.synchronize()
    assert int(cnt.count_nonzero()) == 0, "stream-K counters left non-zero"
    for name in ("hip", "hip one pass", "hip stream-K/CU"):
        # fp32 accumulation like CK's, a different summation order: CK's error give or take BF16 rounding
        assert ret[f"{name} rel err"] <= ret["ck rel err"] + 1e-4, ret
        for _ in range(3):  # every mode sums in a fixed order: bitwise run to run
            assert torch.equal(candidates[name](), outs[name]), f"{name}: not bitwise repeatable"
    ret["hip vs ck"] = ret["ck us"] / ret["hip us"]
    return ret


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning("gemm_a8w8_blockscale_verify_gfx942 unsupported on %s; skipping", get_gfx_runtime())
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter, description="config input of test"
    )
    parser.add_argument(
        "-m",
        type=int,
        nargs="*",
        # the verify batches of 11 to 32 sequences at 6 rows each (MTP, K = 5), the edges of each row tile and
        # of the kernel's range
        default=[33, 64, 65, 66, 96, 97, 126, 128, 144, 160, 191, 192],
    )
    parser.add_argument(
        "-nk",
        type=lambda s: tuple(int(x) for x in s.split(",")),
        nargs="*",
        default=list(ROUTES),
        help="N,K of the projections",
    )
    args = parser.parse_args()
    df = [test_gemm_a8w8_blockscale_verify(m, n, k) for (n, k), m in itertools.product(args.nk, args.m)]
    df = pd.DataFrame(df)
    aiter.logger.info("gemm_a8w8_blockscale_verify_gfx942 summary (markdown):\n%s", df.to_markdown(index=False))


if __name__ == "__main__":
    main()
