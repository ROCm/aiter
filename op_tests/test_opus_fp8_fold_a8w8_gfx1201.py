# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Correctness + timing for the gfx1201 folded-fp8 GEMM.

    python3 op_tests/test_opus_fp8_fold_a8w8_gfx1201.py

The per-128K block scale must be baked into the fp8 bytes first (``fold_scale``); the kernel
then runs a plain fp8 GEMM.  The fold adds one fp8 rounding, so the result is checked against a
plain fp8 GEMM of the folded operands.  ``--exact-info`` additionally prints the deviation from
an exact block-scale answer.

Both weight layouts and both split-K paths are covered:
    cfg_id=-1  W row-major [N, K]
    cfg_id=-5  W pre-swizzled [K/64, N, 64]   (wpack_weight)
"""

import argparse
import sys

import torch

from aiter.jit.utils.chip_info import get_gfx_runtime as get_gfx
from aiter.ops.opus.opus_fp8_fold_a8w8_gfx1201 import (
    fold_scale,
    gemm_a8w8_blockscale_prequantized,
    recommend_wpack,
    wpack_weight,
)

DEFAULT_SHAPES = [
    (16, 4608, 7168),
    (64, 4608, 7168),
    (128, 7168, 5120),
    (256, 7168, 2304),
    (512, 8192, 5120),
    (1024, 7168, 7168),
    (4096, 4096, 4096),
    (128, 512, 7168),
    (16, 1536, 7168),
]


def make_scales(m, n, k, bk=128, bn=128):
    # keep the scale range modest: |t*s| must stay inside fp8 e4m3 (fold_scale checks this)
    xs = torch.rand(m, (k + bk - 1) // bk, device="cuda", dtype=torch.float32) + 0.5
    ws = (
        torch.rand(
            (n + bn - 1) // bn, (k + bk - 1) // bk, device="cuda", dtype=torch.float32
        )
        + 0.5
    )
    return xs, ws


def exact_reference(x, w, xs, ws, bk=128):
    """Y[m,n] = sum_kb (sum_{k in kb} x*w) * sx[kb] * sw[kb] - the exact block-scale answer."""
    m, k = x.shape
    n = w.shape[0]
    acc = torch.zeros(m, n, device="cuda", dtype=torch.float32)
    for kb in range((k + bk - 1) // bk):
        k0, k1 = kb * bk, min((kb + 1) * bk, k)
        xa = x[:, k0:k1].float() * xs[:, kb : kb + 1]
        wn = ws[:, kb].repeat_interleave(bk)[:n].unsqueeze(1)
        acc += xa @ (w[:, k0:k1].float() * wn).t()
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", nargs=3, type=int, action="append", default=None)
    ap.add_argument("--reps", type=int, default=13)
    ap.add_argument("--tol", type=float, default=2e-2)
    ap.add_argument(
        "--exact-info",
        action="store_true",
        help="also print the deviation from the exact block-scale answer",
    )
    args = ap.parse_args()
    shapes = [tuple(s) for s in args.shape] if args.shape else DEFAULT_SHAPES

    if get_gfx() != "gfx1201":
        print(f"skip: this kernel is gfx1201-only, found {get_gfx()}")
        return 0

    print(
        f"{'shape':>18} {'cfg':>4} {'err vs folded ref':>18}"
        + (f" {'err vs exact':>13}" if args.exact_info else "")
        + "  result"
    )
    failures = 0
    for m, n, k in shapes:
        torch.manual_seed(0)
        x = (torch.rand(m, k, device="cuda") * 2).to(torch.float8_e4m3fn)
        w = (torch.rand(n, k, device="cuda") * 2).to(torch.float8_e4m3fn)
        xs, ws = make_scales(m, n, k)
        xf = fold_scale(x, xs, 128)
        wf = fold_scale(w, ws, 128)
        ref = xf.float() @ wf.float().t()
        rms = ref.pow(2).mean().sqrt().clamp_min(1e-12)
        exact = exact_reference(x, w, xs, ws) if args.exact_info else None
        for use_wpack in (False, True):
            if use_wpack and recommend_wpack(m, n, k) != 1:
                continue
            wi = wpack_weight(wf) if use_wpack else wf
            y = gemm_a8w8_blockscale_prequantized(
                xf, wi, cfg_id=-5 if use_wpack else -1
            )
            torch.cuda.synchronize()
            err = ((y.float() - ref).pow(2).mean().sqrt() / rms).item()
            # Assert rather than only record, so a regression fails the test loudly even when the
            # caller ignores the exit code.  The threshold is 20x the ~1e-03 that bf16 output
            # rounding alone produces, so it catches wrong results but not run-to-run noise.
            assert y.shape == (m, n), f"{m}x{n}x{k}: output shape {tuple(y.shape)}"
            assert torch.isfinite(y.float()).all(), f"{m}x{n}x{k}: non-finite output"
            assert err <= args.tol, (
                f"{m}x{n}x{k} cfg={-5 if use_wpack else -1} wpack={use_wpack}: "
                f"relative RMS {err:.3e} exceeds tolerance {args.tol:.3e}"
            )
            ok = err <= args.tol
            failures += 0 if ok else 1
            line = f"{f'{m}x{n}x{k}':>18} {-5 if use_wpack else -1:>4} {err:18.2e}"
            if exact is not None:
                er = (
                    (y.float() - exact).pow(2).mean().sqrt()
                    / exact.pow(2).mean().sqrt().clamp_min(1e-12)
                ).item()
                line += f" {er:13.2e}"
            print(line + f"  {'OK' if ok else 'FAIL'}", flush=True)
            del y
        del x, w, xf, wf, ref, exact
        torch.cuda.empty_cache()

    print(f"\n{'ALL OK' if failures == 0 else f'{failures} FAILURES'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
