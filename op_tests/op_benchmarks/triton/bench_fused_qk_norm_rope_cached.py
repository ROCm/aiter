# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Benchmark fused_qk_norm_rope_cached: Q/K RMSNorm + partial RoPE, in place.

The default shapes are the documented shape (56 heads, 96 of 128 dims rotated)
and the shapes of the unit test whose rows Triton splits over warps.

Usage:
    python bench_fused_qk_norm_rope_cached.py -M 128 2048 --metric time
"""

import functools

import triton

from aiter.ops.triton.rope.fused_qk_norm_rope_cached import fused_qk_norm_rope_cached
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
from op_tests.triton_tests.rope.test_fused_qk_norm_rope_cached import make

_POOL_KEYS = ["q", "k", "q_weight", "k_weight", "cos_sin_cache"]

# (heads, head_dim, rotary_dim, dtype)
SHAPES = [
    (56, 128, 96, "bf16"),  # MiniMax-H3, the documented shape
    (56, 128, 96, "fp32"),
    (24, 72, 72, "bf16"),  # a row is split over warps, also in the next two
    (24, 120, 90, "bf16"),
    (8, 120, 120, "fp32"),
]


def get_x_vals(args):
    return [(tokens, *shape) for shape in SHAPES for tokens in args.M]


def benchmark_qk_norm_rope(
    tokens, heads, head_dim, rotary_dim, dtype, metric, bencher, **_
):
    gen = functools.partial(
        make, tokens, heads, head_dim, rotary_dim, str_to_torch_dtype[dtype]
    )
    pool = bencher.build_pool([gen], [_POOL_KEYS])
    time_ms = bencher.bench(fused_qk_norm_rope_cached)
    if metric == "time":
        return time_ms
    if metric == "bandwidth":
        # q and k are read and written in place.
        q = pool[0]["q"]
        return 4 * q.numel() * q.element_size() / time_ms * 1.0e-6
    raise ValueError(f"Unsupported metric: {metric}")


def run_benchmark(args):
    ylabel = {"time": "Time (ms)", "bandwidth": "Bandwidth (GB/s)"}[args.metric]
    benchmark = triton.testing.Benchmark(
        x_names=["tokens", "heads", "head_dim", "rotary_dim", "dtype"],
        x_vals=get_x_vals(args),
        line_arg="provider",
        line_vals=[args.metric],
        line_names=[args.metric],
        styles=[("green", "-")],
        ylabel=ylabel,
        plot_name=get_caller_name_no_ext(),
        args={
            "metric": args.metric,
            "bencher": RotatingBufferBench.from_dict(
                {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
            ),
        },
    )
    triton.testing.perf_report([benchmark])(benchmark_qk_norm_rope).run(
        save_path="." if args.output else None,
        print_data=True,
    )


def main():
    parser = get_parser(kernel_name="fused_qk_norm_rope_cached")
    parser.description = __doc__
    parser.add_argument(
        "-M",
        type=positive_int,
        nargs="+",
        default=[128, 2048],
        help="token counts to sweep",
    )
    override_parser_action(
        parser, action="--metric", choices=["time", "bandwidth"], default="time"
    )
    parser.add_argument("--output", action="store_true", help="save the plot and CSV")
    run_benchmark(parser.parse_args())


if __name__ == "__main__":
    main()
