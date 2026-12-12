# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Benchmark for copy_heads, which copies a token-major [sequence, heads, head_dim] tensor
into a head-major buffer, against torch copy_.

The default shapes are the per-rank sequence chunks of Wan2.2 (75352 tokens, 40 heads) split
over 8, 4 and 2 ranks. The time is from CUDA-graph replay over rotating buffers.
"""

import functools
import sys

import torch
import triton

from aiter.ops.triton.attention.utils import copy_heads
from op_tests.op_benchmarks.triton.utils.argparse import (
    get_do_bench_graph_kwargs,
    get_parser,
    get_rot_bufs_kwargs,
    override_parser_action,
    positive_int,
    pow2_int,
)
from op_tests.op_benchmarks.triton.utils.benchmark_utils import get_caller_name_no_ext
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)

# (sequence, heads)
DEFAULT_SHAPES = [(9419, 40), (18838, 40), (37676, 40)]
DTYPES = {"bf16": torch.bfloat16, "fp8": torch.float8_e4m3fn}
_POOL_KEYS = ["src", "dst"]


def _inputs(sequence, heads, head_dim, dtype):
    src = torch.randn((sequence, heads, head_dim), device="cuda").to(dtype)
    dst = torch.empty((heads, sequence, head_dim), dtype=dtype, device="cuda")
    return src, dst


def benchmark(args):
    dtype = DTYPES[args.dtype]
    unit = "us" if args.metric == "time" else "GB/s"
    config = triton.testing.Benchmark(
        x_names=["sequence", "heads"],
        x_vals=[tuple(args.shape)] if args.shape else DEFAULT_SHAPES,
        line_arg="provider",
        line_vals=["triton", "torch"],
        line_names=["copy_heads", "torch copy_"],
        styles=[("green", "-"), ("blue", "-")],
        ylabel=unit,
        plot_name=get_caller_name_no_ext(),
        args={},
    )
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )

    @triton.testing.perf_report([config])
    def bench_copy_heads(sequence, heads, provider):
        gen = functools.partial(_inputs, sequence, heads, args.head_dim, dtype)
        bencher.build_pool([gen], [_POOL_KEYS])

        def copy(src, dst):
            if provider == "triton":
                copy_heads(dst, src.transpose(0, 1))
            else:
                dst.copy_(src.transpose(0, 1))

        ms = bencher.bench(copy)
        if args.metric == "time":
            return ms * 1e3
        moved = 2 * sequence * heads * args.head_dim * dtype.itemsize
        return moved * 1e-9 / (ms * 1e-3)

    bench_copy_heads.run(
        save_path="." if args.o else None, print_data=True, show_plots=False
    )


def parse_args():
    parser = get_parser(kernel_name="Head-major copy")
    parser.add_argument(
        "--shape",
        type=positive_int,
        nargs=2,
        metavar=("SEQUENCE", "HEADS"),
        help="One shape to benchmark instead of the default shapes",
    )
    parser.add_argument("--head-dim", type=pow2_int, default=128, help="Head dimension")
    parser.add_argument("--dtype", type=str, default="bf16", choices=list(DTYPES))
    override_parser_action(
        parser, action="--metric", choices=["time", "bandwidth"], default="time"
    )
    parser.add_argument(
        "-o", action="store_true", default=False, help="Write results to CSV"
    )
    args = parser.parse_args()
    if args.model:
        parser.error("--model is not supported; use --shape")
    return args


def main():
    args = parse_args()
    torch.manual_seed(0)
    benchmark(args)


if __name__ == "__main__":
    sys.exit(main())
