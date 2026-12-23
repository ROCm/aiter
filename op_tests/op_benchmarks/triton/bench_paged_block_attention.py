# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Benchmark the attention of a drafted block over a paged prefix."""

from functools import partial

import triton

from aiter.ops.triton.attention.paged_block_attention import paged_block_attention
from op_tests.op_benchmarks.triton.utils.argparse import (
    get_do_bench_graph_kwargs,
    get_parser,
    get_rot_bufs_kwargs,
)
from op_tests.op_benchmarks.triton.utils.benchmark_utils import get_caller_name_no_ext
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)
from op_tests.triton_tests.attention.test_paged_block_attention import (
    generate_paged_block_attention_inputs,
)

_BLOCK_ROWS = 8
_WINDOW = 2048
_BATCH_SIZES = (1, 2, 4, 8, 16, 32, 48, 64)


def run_benchmark(args):
    batch_sizes = (args.batch_size,) if args.batch_size else _BATCH_SIZES
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )
    benchmark = triton.testing.Benchmark(
        x_names=["B"],
        x_vals=list(batch_sizes),
        line_arg="provider",
        line_vals=["triton"],
        line_names=["AIter Triton"],
        styles=[("green", "-")],
        ylabel="us",
        plot_name=f"{get_caller_name_no_ext()}_prefix{args.prefix}",
        args={},
    )

    @triton.testing.perf_report([benchmark])
    def bench_fn(B, provider):
        del provider
        generator = partial(generate_paged_block_attention_inputs, [args.prefix] * B)
        names = [
            "q",
            "k",
            "v",
            "k_cache",
            "v_cache",
            "prefix_lens",
            "block_tables",
        ]
        bencher.build_pool([lambda: tuple(generator().values())], [names])

        def operation(**inputs):
            return paged_block_attention(
                **inputs, block_rows=_BLOCK_ROWS, window=_WINDOW
            )

        return bencher.bench(operation) * 1000

    bench_fn.run(save_path="." if args.output else None, print_data=True)


def parse_args():
    parser = get_parser(kernel_name="paged_block_attention")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--prefix", type=int, default=50000)
    parser.add_argument("-o", "--output", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run_benchmark(parse_args())
