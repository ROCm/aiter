# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Benchmark fused LayerNorm with table-indexed AdaLN modulation."""

import functools
import sys

import torch
import triton

from aiter.ops.triton.fusions.fused_rmsnorm_indexed_adaln import (
    fused_layernorm_indexed_adaln,
)
from op_tests.op_benchmarks.triton.utils.argparse import (
    get_do_bench_graph_kwargs,
    get_parser,
    get_rot_bufs_kwargs,
    override_parser_action,
)
from op_tests.op_benchmarks.triton.utils.benchmark_utils import (
    get_caller_name_no_ext,
    print_vgpr,
)
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)
from op_tests.triton_tests.fusions.test_fused_rmsnorm_indexed_adaln import make

# (tokens, hidden, table rows) for the diffusion transformers this op targets.
# Tokens is batch x sequence. The table holds one row per batch sample.
_SHAPES = (
    (8192, 1152, 2),  # PixArt-XL 1024px
    (2048, 2432, 2),  # SD3.5-Large image stream
    (666, 2432, 2),  # SD3.5-Large context stream
    (32760, 1536, 1),  # Wan2.1-1.3B, 81 frames at 480p
    (4096, 3072, 1),  # FLUX.1 image stream
)
_HIDDEN = 1536


def bench_fn_impl(M, N, G, metric, args, bencher):
    gen = functools.partial(
        make, M, N, G, torch.bfloat16, "cuda", runs=not args.scattered
    )
    bencher.build_pool([gen], [["x", "weight", "shift", "scale", "indices", "bias"]])

    def run(x, weight, shift, scale, indices, bias):
        return fused_layernorm_indexed_adaln(
            x,
            shift,
            scale,
            indices,
            weight=weight if args.affine != "none" else None,
            bias=bias if args.affine == "weight_bias" else None,
        )

    ms = bencher.bench(run)
    if metric == "time":
        return ms * 1000  # us
    if metric == "bandwidth":
        # Two reads of the input and one output write, excluding table reads.
        return 3 * M * N * torch.bfloat16.itemsize / (ms * 1e-3) * 1e-9
    raise ValueError(f"unknown metric {metric}")


def run_benchmark(args):
    metrics = ["time", "bandwidth"] if args.metric == "all" else [args.metric]
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )
    x_vals = [(args.M, args.N, args.G)] if args.M else list(_SHAPES)

    benchmark = triton.testing.Benchmark(
        x_names=["M", "N", "G"],
        x_vals=x_vals,
        line_arg="metric",
        line_vals=metrics,
        line_names=[f"triton_{m}" for m in metrics],
        styles=[("red", "-"), ("blue", "-")][: len(metrics)],
        ylabel="",
        plot_name=get_caller_name_no_ext()
        + ("_scattered" if args.scattered else "_runs"),
        args={},
    )

    @triton.testing.perf_report([benchmark])
    def bench_fn(M, N, G, metric):
        return bench_fn_impl(M, N, G, metric, args, bencher)

    bench_fn.run(save_path="." if args.o else None, print_data=True)


def parse_args():
    parser = get_parser(kernel_name="fused layernorm indexed adaln")
    parser.add_argument("-M", type=int, default=None, help="Number of tokens")
    parser.add_argument("-N", type=int, default=_HIDDEN, help="Hidden size")
    parser.add_argument(
        "-G", type=int, default=2, help="Modulation table rows, with -M"
    )
    parser.add_argument(
        "--affine",
        type=str,
        default="none",
        choices=["none", "weight", "weight_bias"],
        help="LayerNorm affine parameters (default: none, as in the DiT blocks)",
    )
    parser.add_argument(
        "--scattered",
        action="store_true",
        help="Random index per token instead of runs of one index",
    )
    override_parser_action(
        parser, action="--metric", choices=["all", "time", "bandwidth"], default="all"
    )
    parser.add_argument(
        "-print_vgpr",
        action="store_true",
        default=False,
        help="Print VGPR usage for Triton kernels",
    )
    parser.add_argument(
        "-o", action="store_true", default=False, help="Write results to a CSV file"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.print_vgpr:
        print("Retrieving VGPR usage for fused_layernorm_indexed_adaln...")
        print_vgpr(lambda: run_benchmark(args), get_caller_name_no_ext())
        return 0
    run_benchmark(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
