# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Benchmark dynamic_per_token_quant_fp8_i8: one scale for each row, int8 or FP8 output.

Usage:
    python bench_dynamic_per_token_quant_fp8_i8.py --shape 1024 4096 --layouts contiguous
"""

import functools

import torch
import triton

from aiter.ops.triton.quant import dynamic_per_token_quant_fp8_i8
from aiter.ops.triton.utils.types import str_to_torch_dtype
from op_tests.op_benchmarks.triton.utils.argparse import (
    get_do_bench_graph_kwargs,
    get_parser,
    get_rot_bufs_kwargs,
    override_parser_action,
    positive_int,
)
from op_tests.op_benchmarks.triton.utils.benchmark_utils import get_caller_name_no_ext
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)

_POOL_KEYS = ["qx", "x_in", "scale_out"]

# Two shapes of the unit test, then a (1024, 4096) activation with one scale for
# each group of 128 values (per_1x128) and with one scale for each token.
SHAPES = [(1024, 128), (32, 4096), (32768, 128), (1024, 4096)]

# Layout: (row-strided input, row-strided output)
LAYOUTS = {
    "contiguous": (False, False),
    "3d_output": (False, False),
    "strided_both": (True, True),
    "strided_input": (True, False),
    "strided_output": (False, True),
}


def _view_2d(buf, strided):
    """An (M, N) view of an (M, 2 * N) buffer: the left half, or the first rows."""
    M, N = buf.shape[0], buf.shape[1] // 2
    return buf[:, :N] if strided else buf.view(-1)[: M * N].view(M, N)


def generate_inputs(M, N, dtype, dtype_quant, layout):
    # Each layout uses buffers of the same size, so the pools have the same length.
    strided_input, strided_output = LAYOUTS[layout]
    x_buf = torch.randn((M, 2 * N), dtype=dtype, device="cuda")
    qx_buf = torch.empty((M, 2 * N), dtype=dtype_quant, device="cuda")
    qx = _view_2d(qx_buf, strided_output)
    if layout == "3d_output":
        qx = qx.view(4, -1, N)
    scale_out = torch.empty(M, dtype=torch.float32, device="cuda")
    return qx, _view_2d(x_buf, strided_input), scale_out


def get_x_vals(args):
    shapes = [tuple(args.shape)] if args.shape else SHAPES
    return [
        (*shape, layout, dtype_quant)
        for dtype_quant in args.quant_dtypes
        for layout in args.layouts
        for shape in shapes
    ]


def benchmark_per_token_quant(M, N, layout, dtype_quant, dtype, metric, bencher):
    gen = functools.partial(
        generate_inputs,
        M,
        N,
        str_to_torch_dtype[dtype],
        str_to_torch_dtype[dtype_quant],
        layout,
    )
    pool = bencher.build_pool([gen], [_POOL_KEYS])
    time_ms = bencher.bench(dynamic_per_token_quant_fp8_i8)
    if metric == "time":
        return time_ms
    if metric == "bandwidth":
        # The kernel reads x_in once and writes qx and scale_out once.
        num_bytes = sum(t.numel() * t.element_size() for t in pool[0].values())
        return num_bytes / time_ms * 1.0e-6
    raise ValueError(f"Unsupported metric: {metric}")


def run_benchmark(args):
    ylabel = {"time": "Time (ms)", "bandwidth": "Bandwidth (GB/s)"}[args.metric]
    benchmark = triton.testing.Benchmark(
        x_names=["M", "N", "layout", "dtype_quant"],
        x_vals=get_x_vals(args),
        line_arg="metric",
        line_vals=[args.metric],
        line_names=[args.metric],
        styles=[("green", "-")],
        ylabel=ylabel,
        plot_name=get_caller_name_no_ext(),
        args={
            "dtype": args.dtype,
            "bencher": RotatingBufferBench.from_dict(
                {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
            ),
        },
    )
    triton.testing.perf_report([benchmark])(benchmark_per_token_quant).run(
        save_path="." if args.output else None,
        print_data=True,
    )


def main():
    parser = get_parser(kernel_name="dynamic_per_token_quant_fp8_i8")
    parser.description = __doc__
    parser.add_argument(
        "--shape",
        type=positive_int,
        nargs=2,
        metavar=("M", "N"),
        help="one shape instead of the default ones; 3d_output needs a multiple of 4 as M",
    )
    parser.add_argument(
        "--layouts",
        nargs="+",
        choices=list(LAYOUTS),
        default=list(LAYOUTS),
        help="row layouts of the input and the output",
    )
    parser.add_argument(
        "--dtype", choices=["fp16", "bf16", "fp32"], default="bf16", help="input dtype"
    )
    parser.add_argument(
        "--quant-dtypes",
        nargs="+",
        choices=["int8", "fp8e4m3"],
        default=["int8", "fp8e4m3"],
        help="output dtypes",
    )
    override_parser_action(
        parser, action="--metric", choices=["time", "bandwidth"], default="time"
    )
    parser.add_argument("--output", action="store_true", help="save the plot and CSV")
    run_benchmark(parser.parse_args())


if __name__ == "__main__":
    main()
