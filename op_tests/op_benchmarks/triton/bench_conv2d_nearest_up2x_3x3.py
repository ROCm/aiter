# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Benchmark the fused Triton nearest x2 upsample and 3x3 convolution."""

import functools
import sys

import torch
import triton

from aiter.ops.triton.conv.conv2d_nearest_up2x_3x3 import conv2d_nearest_up2x_3x3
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
from op_tests.triton_tests.conv.test_conv2d_nearest_up2x_3x3 import (
    generate_nearest_up2x_conv3x3_inputs,
)

arg_to_torch_dtype = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}

# (N, C, K, H, W) with H, W before the upsample: Wan VAE decode upsample convs
# (per-frame Conv2d calls, N = frames per call). Wan2.1 T2V 1.3B at 480 x 832
# and Wan2.2 TI2V 5B at 704 x 1280.
_SHAPES = [
    (2, 384, 192, 60, 104),
    (4, 384, 192, 120, 208),
    (4, 192, 96, 240, 416),
    (2, 1024, 1024, 44, 80),
    (4, 1024, 1024, 88, 160),
    (4, 512, 512, 176, 320),
]


def get_benchmark_shapes(args):
    """Return [(N, C, K, H, W), ...] for the current CLI args."""
    if args.shape:
        return [tuple(args.shape)]
    return _SHAPES


def bench_fn_impl(N, C, K, H, W, metric, args, bencher):
    dtype = arg_to_torch_dtype[args.dtype]
    _p_gen = functools.partial(
        generate_nearest_up2x_conv3x3_inputs, N, C, K, H, W, dtype, True
    )
    bencher.build_pool([_p_gen], [["x", "weight", "bias"]])

    ms = bencher.bench(conv2d_nearest_up2x_3x3)
    if metric == "time":
        return ms  # ms
    if metric == "throughput":
        # Multiply-adds of the conv on the upsampled tensor.
        flops = 2.0 * N * K * C * 9 * (2 * H) * (2 * W)
        return flops / (ms * 1e-3) * 1e-12  # TFLOPS
    raise ValueError(f"unknown metric {metric}")


def run_benchmark(args):
    metrics = ("time", "throughput") if args.metric == "all" else (args.metric,)

    benchmark = triton.testing.Benchmark(
        x_names=["N", "C", "K", "H", "W"],
        x_vals=get_benchmark_shapes(args),
        line_arg="metric",
        line_vals=list(metrics),
        line_names=[f"triton_{m}" for m in metrics],
        styles=[("red", "-"), ("blue", "-")][: len(metrics)],
        ylabel="",
        plot_name=get_caller_name_no_ext() + f"_{args.dtype}",
        args={},
    )
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )

    @triton.testing.perf_report([benchmark])
    def bench_fn(N, C, K, H, W, metric):
        return bench_fn_impl(N, C, K, H, W, metric, args, bencher)

    bench_fn.run(save_path="." if args.o else None, print_data=True)


def parse_args():
    parser = get_parser(kernel_name="nearest x2 upsample + 3x3 conv2d")
    parser.add_argument(
        "--shape",
        type=int,
        nargs=5,
        default=None,
        metavar=("N", "C", "K", "H", "W"),
        help="One shape (H, W before the upsample); default: Wan VAE upsample convs",
    )
    parser.add_argument(
        "--dtype", type=str, default="bf16", choices=list(arg_to_torch_dtype)
    )
    override_parser_action(
        parser,
        action="--metric",
        choices=["all", "time", "throughput"],
        default="all",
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
        print("Retrieving VGPR usage for conv2d_nearest_up2x_3x3 Triton kernels...")
        print_vgpr(lambda: run_benchmark(args), get_caller_name_no_ext())
        return 0
    run_benchmark(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
