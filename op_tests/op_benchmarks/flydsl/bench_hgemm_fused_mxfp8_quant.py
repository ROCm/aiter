# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""One GEMM launch with FP32 and MXFP8 outputs against GEMM and quantizer launches.

All arms start from BF16 A[M, K] and B[N, K]. They give the first ``split`` columns
of ``A @ B.T`` in FP32 and the other columns in MXFP8:

- ``joint``: one FP32 GEMM, the tail as BF16, then ``per_1x32_mx_quant_hip``. The
  quantizer reads 16-bit input only, so the tail needs a conversion launch.
- ``separate``: an FP32 GEMM for the head and a BF16 GEMM for the tail, then the same
  quantizer.
- ``fused``: ``flydsl_hgemm_fused_mxfp8_quant``.

The GEMMs of the first two arms are the fastest of ``tgemm.mm`` (which calls hipBLASLt
for a shape without a tuned row) and the tiles of ``_BASELINE_TILES``, chosen for each
row count and mode in a first pass. At the default row counts and shape, one of them is
within 3 % of the fastest tile found in a race over all tiles that AITER's tuner tries
(``get_flydsl_a16w16_configs``). The fused function refuses rows outside its range.
There, the ``fused`` arm is the kernel with its fastest tile: it shows the loss that
the refusal avoids.

``cold`` reads 2 GiB before each timed launch, so A and B come from memory. A model
does this: each layer has its own weight. ``warm`` runs the arm once more in between.
The times are medians of ``--calls`` GPU event pairs, then of ``--rounds`` rounds in
alternating order. An empty event pair reads about 8 us, which all arms include.

Run:
    python op_tests/op_benchmarks/flydsl/bench_hgemm_fused_mxfp8_quant.py
    python op_tests/op_benchmarks/flydsl/bench_hgemm_fused_mxfp8_quant.py -m 480 2014
"""

import argparse
import statistics

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.gemm_kernels import (
    _FUSED_MXFP8_QUANT_TILES,
    flydsl_hgemm,
    flydsl_hgemm_fused_mxfp8_quant,
    flydsl_hgemm_fused_mxfp8_quant_supported,
    fused_mxfp8_quant_tile,
)
from aiter.ops.flydsl.kernels.gemm_a16w16_gfx950 import (
    GEMM_A16W16_DTYPE_BF16,
    SPLIT_K_SEMAPHORE_MAX_LEN,
    gemm_a16w16_fused_mxfp8_quant,
    split_k_workspace_supported,
)
from aiter.ops.flydsl.kernels.kernels_common import ceildiv
from aiter.tuned_gemm import tgemm

_ROWS = [256, 384, 448, 512, 672, 1024, 1340, 2014, 3072, 4096, 4416]
_ROWS += [4608, 6144, 8160, 16320]  # refused
_MODES = ("cold", "warm")
# The tiles of the joint GEMM and of the separate GEMMs for the head and the tail.
_BASELINE_FIELDS = (
    *("block_m", "block_n", "block_k", "stages", "split_k"),
    *("m_waves", "n_waves", "k_waves", "group_m", "policy"),
)
_BASELINE_TILES = {
    "joint": (
        (64, 64, 64, 6, 1, 4, 2, 1, 0, "ft"),
        (64, 64, 64, 4, 1, 2, 2, 1, 0, "ft"),
        (64, 64, 64, 8, 2, 4, 2, 1, 0, "ft"),
        (64, 96, 128, 4, 1, 2, 2, 2, 0, "ft"),
        (96, 64, 64, 8, 2, 2, 4, 1, 0, "ft"),
        (64, 128, 64, 4, 1, 2, 4, 1, 0, "ft"),
        (128, 96, 64, 4, 1, 4, 2, 2, 0, "ft"),
        (128, 128, 64, 5, 1, 4, 4, 1, 4, "ft"),
        (192, 128, 64, 4, 1, 4, 4, 1, 4, "ft"),
        (128, 256, 64, 2, 1, 2, 4, 1, 4, "ht"),
    ),
    "head": (
        (32, 32, 64, 8, 4, 2, 2, 1, 0, "ft"),
        (32, 128, 64, 8, 3, 2, 4, 1, 0, "ft"),
        (64, 64, 64, 6, 4, 4, 2, 1, 0, "ft"),
        (64, 64, 64, 4, 1, 4, 2, 1, 4, "ft"),
        (64, 64, 128, 5, 1, 2, 2, 2, 4, "ft"),
        (64, 64, 64, 8, 3, 4, 2, 1, 0, "ft"),
        (96, 64, 64, 6, 1, 2, 4, 1, 4, "ft"),
        (96, 64, 64, 5, 1, 2, 4, 1, 4, "ft"),
        (96, 64, 64, 4, 1, 2, 1, 1, 4, "ft"),
        (64, 128, 64, 6, 3, 2, 4, 1, 0, "ft"),
        (64, 128, 64, 6, 1, 2, 4, 1, 4, "ft"),
        (64, 128, 64, 6, 4, 2, 4, 1, 0, "ft"),
        (96, 128, 64, 4, 1, 2, 4, 2, 0, "ft"),
        (128, 256, 64, 2, 1, 2, 4, 1, 4, "ht"),
    ),
    "tail": (
        (128, 64, 64, 4, 5, 4, 2, 1, 0, "ft"),
        (96, 96, 64, 5, 4, 2, 2, 1, 0, "ft"),
        (96, 128, 64, 4, 3, 2, 4, 1, 0, "ft"),
        (96, 128, 64, 4, 1, 2, 4, 2, 0, "ft"),
        (128, 96, 64, 4, 4, 4, 2, 1, 0, "ft"),
        (128, 96, 64, 4, 2, 4, 2, 1, 0, "ft"),
        (128, 96, 64, 4, 1, 4, 2, 1, 4, "ft"),
        (192, 96, 64, 4, 1, 4, 2, 1, 4, "ft"),
        (192, 128, 64, 4, 3, 4, 4, 1, 0, "ft"),
        (160, 192, 64, 3, 1, 2, 4, 1, 16, "ft"),
        (256, 256, 64, 2, 2, 2, 4, 1, 0, "ht"),
    ),
}


def _tile_name(tile):
    name = "{block_m}x{block_n}x{block_k}x{stages}".format(**tile)
    return name + (f"/{tile['split_k']}" if tile.get("split_k", 1) > 1 else "")


def _time_us(fn, mode, calls, evictor):
    """Median GPU time of ``fn``. The read of ``evictor`` takes about 0.4 ms of GPU
    time, in which the host queues the launches, so no host gap is timed."""
    pairs = []
    for _ in range(calls):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        evictor.sum()
        if mode == "warm":
            fn()
        start.record()
        fn()
        end.record()
        pairs.append((start, end))
    torch.cuda.synchronize()
    return statistics.median(s.elapsed_time(e) for s, e in pairs) * 1e3


def _quantize(tail):
    return aiter.per_1x32_mx_quant_hip(
        tail, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
    )


def _launchable(m, n, tile):
    """Split-K keeps one counter per output tile, for a limited number of tiles."""
    tiles = ceildiv(m, tile["block_m"]) * ceildiv(n, tile["block_n"])
    return tile["split_k"] == 1 or tiles <= SPLIT_K_SEMAPHORE_MAX_LEN


def _gemms(kind, a, b):
    """The candidates for one GEMM of a baseline: pairs of name and function."""
    dtype = torch.bfloat16 if kind == "tail" else torch.float32
    m, n = a.shape[0], b.shape[0]

    def launch(tile):
        # A second kernel adds BF16 split-K parts faster, up to an output size.
        workspace = kind == "tail" and split_k_workspace_supported(
            m, n, tile["split_k"], GEMM_A16W16_DTYPE_BF16, False
        )
        return flydsl_hgemm(a, b, out_dtype=dtype, split_k_workspace=workspace, **tile)

    tiles = [dict(zip(_BASELINE_FIELDS, t)) for t in _BASELINE_TILES[kind]]
    return [("tgemm.mm", lambda: tgemm.mm(a, b, None, dtype))] + [
        (_tile_name(t), lambda t=t: launch(t)) for t in tiles if _launchable(m, n, t)
    ]


def _fused(a, b, split):
    """The candidates for the fused arm: the public function or, if it refuses, every
    tile."""
    (m, k), n = a.shape, b.shape[0]
    if flydsl_hgemm_fused_mxfp8_quant_supported(m, n, k, split):
        name = _tile_name(fused_mxfp8_quant_tile(m, n))
        return [(name, lambda: flydsl_hgemm_fused_mxfp8_quant(a, b, split))]

    def launch(tile):
        head = torch.empty(m, split, dtype=torch.float32, device="cuda")
        y = torch.empty(m, n - split, dtype=dtypes.fp8, device="cuda")
        scale = torch.empty(m, (n - split) // 32, dtype=dtypes.fp8_e8m0, device="cuda")
        gemm_a16w16_fused_mxfp8_quant(a, b.t(), head, y, scale, tile)
        return head, y, scale

    return [(_tile_name(t), lambda t=t: launch(t)) for t in _FUSED_MXFP8_QUANT_TILES]


def bench_rows(m, n, k, split, rounds, calls, evictor):
    torch.manual_seed(m)
    a = (torch.randn(m, k, device="cuda") / k**0.5).to(torch.bfloat16)
    b = torch.randn(n, k, device="cuda").to(torch.bfloat16)
    b_head, b_tail = b[:split].clone(), b[split:].clone()

    def fastest(candidates, mode):
        for _, fn in candidates:
            fn()  # compile and load before the first timed launch
        return min(candidates, key=lambda c: _time_us(c[1], mode, 5, evictor))

    def arms(mode):
        joint, joint_gemm = fastest(_gemms("joint", a, b), mode)
        head, head_gemm = fastest(_gemms("head", a, b_head), mode)
        tail, tail_gemm = fastest(_gemms("tail", a, b_tail), mode)
        fused, fused_fn = fastest(_fused(a, b, split), mode)

        def joint_arm():
            out = joint_gemm()
            return (out[:, :split], *_quantize(out[:, split:].to(torch.bfloat16)))

        return {
            "joint": (joint, joint_arm),
            "separate": (
                f"{head} + {tail}",
                lambda: (head_gemm(), *_quantize(tail_gemm())),
            ),
            "fused": (fused, fused_fn),
        }

    supported = flydsl_hgemm_fused_mxfp8_quant_supported(m, n, k, split)
    row = {"M": m, "supported": supported}
    for mode in _MODES:
        fns = arms(mode)
        times = {name: [] for name in fns}
        for i in range(rounds):
            for name in list(fns)[:: -1 if i % 2 else 1]:
                times[name].append(_time_us(fns[name][1], mode, calls, evictor))
        for name, (kernel, _) in fns.items():
            row[f"{name} {mode}"] = kernel
            row[f"{name} {mode} us"] = statistics.median(times[name])
        best = min(row[f"{name} {mode} us"] for name in ("joint", "separate"))
        row[f"{mode} change %"] = (row[f"fused {mode} us"] / best - 1) * 100
    return row


def main():
    if get_gfx_runtime() != "gfx950":
        aiter.logger.warning("the fused kernel needs gfx950; skipping")
        return
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("-m", "--rows", type=int, nargs="*", default=_ROWS)
    parser.add_argument(
        "-s",
        "--shape",
        type=dtypes.str2tuple,
        default=(2048, 5632, 512),
        help="N,K,split of the weight",
    )
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--calls", type=int, default=41)
    args = parser.parse_args()
    n, k, split = args.shape
    evictor = torch.zeros(1 << 29, device="cuda")
    rows = [
        bench_rows(m, n, k, split, args.rounds, args.calls, evictor) for m in args.rows
    ]
    print(f"N={n}, K={k}, split={split}, median of {args.rounds} rounds")
    for mode in _MODES:
        cols = ["M", "supported"] + [c for c in rows[0] if mode in c.split()]
        print(pd.DataFrame(rows)[cols].to_markdown(index=False, floatfmt=".1f"))


if __name__ == "__main__":
    main()
