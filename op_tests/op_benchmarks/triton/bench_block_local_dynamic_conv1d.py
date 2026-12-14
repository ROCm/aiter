# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Benchmark the public block-local dynamic convolution op."""

from functools import partial

import torch
import triton

from aiter.ops.triton.conv.block_local_dynamic_conv1d import (
    block_local_dynamic_conv1d,
)
from op_tests.op_benchmarks.triton.utils.argparse import (
    get_do_bench_graph_kwargs,
    get_parser,
    get_rot_bufs_kwargs,
)
from op_tests.op_benchmarks.triton.utils.benchmark_utils import get_caller_name_no_ext
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)
from op_tests.triton_tests.conv.test_block_local_dynamic_conv1d import (
    generate_block_local_dynamic_conv1d_inputs,
)

_BLOCK_SIZE = 8
_CHANNELS = 5120
_GROUP_SIZE = 16
_BATCH_SIZES = (1, 8, 32, 128)
_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}


def run_benchmark(args):
    dtype = _DTYPES[args.dtype]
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
        plot_name=f"{get_caller_name_no_ext()}_{args.dtype}",
        args={},
    )

    @triton.testing.perf_report([benchmark])
    def bench_fn(B, provider):
        del provider
        generator = partial(
            generate_block_local_dynamic_conv1d_inputs,
            B * _BLOCK_SIZE,
            _CHANNELS,
            _BLOCK_SIZE,
            _GROUP_SIZE,
            dtype,
        )
        bencher.build_pool([generator], [["x", "delta", "base"]])

        def operation(x, delta, base):
            return block_local_dynamic_conv1d(x, delta, base, _BLOCK_SIZE, _GROUP_SIZE)

        return bencher.bench(operation) * 1000

    bench_fn.run(save_path="." if args.output else None, print_data=True)


def parse_args():
    parser = get_parser(kernel_name="block_local_dynamic_conv1d")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--dtype", choices=tuple(_DTYPES), default="bf16")
    parser.add_argument("-o", "--output", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run_benchmark(parse_args())
