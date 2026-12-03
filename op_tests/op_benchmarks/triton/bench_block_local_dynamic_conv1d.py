# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Benchmark block-local dynamic convolution against a PyTorch reference."""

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

_BLOCK_SIZE = 8
_CHANNELS = 5120
_GROUP_SIZE = 16
_BATCH_SIZES = (1, 8, 32, 128)
_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}


def _torch_reference(x, delta, base):
    coefficients = (
        base.float().unsqueeze(0) + delta.repeat_interleave(_GROUP_SIZE, dim=2).float()
    )
    previous = torch.cat((torch.zeros_like(x[:1]), x[:-1]), dim=0)
    boundary = (torch.arange(x.shape[0], device="cuda") % _BLOCK_SIZE != 0).unsqueeze(1)
    output = coefficients[:, 0].float() * x.float()
    output += coefficients[:, 1].float() * previous.float() * boundary
    return output.to(x.dtype)


def _generate_inputs(batch_size, dtype):
    rows = batch_size * _BLOCK_SIZE
    x = torch.randn((rows, _CHANNELS), dtype=dtype, device="cuda")
    delta = torch.randn((rows, 2, _CHANNELS // _GROUP_SIZE), dtype=dtype, device="cuda")
    base = torch.randn((2, _CHANNELS), dtype=dtype, device="cuda")
    return x, delta, base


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
        line_vals=["aiter", "torch"],
        line_names=["AIter", "PyTorch"],
        styles=[("green", "-"), ("blue", "-")],
        ylabel="us",
        plot_name=f"{get_caller_name_no_ext()}_{args.dtype}",
        args={},
    )

    @triton.testing.perf_report([benchmark])
    def bench_fn(B, provider):
        generator = partial(_generate_inputs, B, dtype)
        bencher.build_pool([generator], [["x", "delta", "base"]])
        if provider == "aiter":

            def operation(x, delta, base):
                return block_local_dynamic_conv1d(
                    x, delta, base, _BLOCK_SIZE, _GROUP_SIZE
                )

        else:
            operation = _torch_reference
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
