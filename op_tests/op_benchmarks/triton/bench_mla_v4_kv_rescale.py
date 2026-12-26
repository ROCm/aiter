# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Benchmark ``to_dma_kv_layout`` (MLA v4 served-to-DMA KV layout converter)."""

import functools
import sys

import triton

from aiter import logger
from aiter.ops.triton.attention.mla_v4_kv_rescale import to_dma_kv_layout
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
from op_tests.triton_tests.attention.test_mla_v4_kv_rescale import (
    generate_mla_v4_kv_rescale_inputs,
)

# Per-row HBM traffic: read 512 B NoPE + 128 B bf16 RoPE, write 512 B DMA row.
_BYTES_PER_ROW = 512 + 64 * 2 + 512


def bench_fn(rows, provider, args):
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )
    gen = functools.partial(generate_mla_v4_kv_rescale_inputs, rows)
    bencher.build_pool([gen], [["kv_nope", "kv_rope"]])

    def _run(kv_nope, kv_rope):
        to_dma_kv_layout(kv_nope, kv_rope)

    ms = bencher.bench(_run)
    if provider == "time":
        return ms * 1e3  # us
    if provider == "bandwidth":
        return (rows * _BYTES_PER_ROW) / (ms * 1e-3) * 1e-9  # GB/s
    raise ValueError(f"Unknown metric: {provider}")


def get_benchmark_shapes(args):
    if args.rows is not None:
        return args.rows
    return [512, 4096, 16384, 65536, 131072]


def run_benchmark(args):
    line_vals = ["time", "bandwidth"] if args.metric == "all" else [args.metric]
    styles = [("red", "-"), ("blue", "-")][: len(line_vals)]
    benchmark = triton.testing.Benchmark(
        x_names=["rows"],
        x_vals=get_benchmark_shapes(args),
        line_arg="provider",
        line_vals=line_vals,
        line_names=line_vals,
        styles=styles,
        ylabel="us / GB/s",
        plot_name=get_caller_name_no_ext(),
        args={},
    )

    @triton.testing.perf_report([benchmark])
    def _run(rows, provider):
        return bench_fn(rows, provider, args)

    _run.run(save_path="." if args.o else None, print_data=True)


def parse_args():
    parser = get_parser(kernel_name="MLA v4 KV DMA layout converter")
    parser.add_argument(
        "--rows",
        type=int,
        nargs="+",
        default=None,
        help="KV row counts to sweep (default: 512 4096 16384 65536 131072)",
    )
    override_parser_action(
        parser,
        action="--metric",
        choices=["time", "bandwidth", "all"],
        default="all",
        help="time is microseconds; bandwidth is GB/s",
    )
    parser.add_argument(
        "--print_vgpr",
        action="store_true",
        default=False,
        help="Print VGPR usage for Triton kernels",
    )
    parser.add_argument(
        "-o",
        action="store_true",
        default=False,
        help="Write performance results to a CSV file",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.print_vgpr:
        logger.info("Retrieving VGPR usage for mla_v4_kv_rescale kernels...")
        print_vgpr(lambda: run_benchmark(args), get_caller_name_no_ext())
        return 0
    run_benchmark(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
