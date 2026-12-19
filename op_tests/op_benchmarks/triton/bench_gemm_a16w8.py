# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
import math

import torch
import triton

from aiter.ops.triton.gemm.basic.gemm_a16w8 import gemm_a16w8
from op_tests.op_benchmarks.triton.utils.argparse import (
    add_argparse_ff,
    get_do_bench_graph_kwargs,
    get_ff_args,
    get_parser,
    get_rot_bufs_kwargs,
)
from op_tests.op_benchmarks.triton.utils.benchmark_utils import (
    get_caller_name_no_ext,
    get_shape_benchmark_object,
    print_vgpr,
)
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)
from op_tests.triton_tests.gemm.basic.test_gemm_a16w8 import generate_inputs


def _generate_bench_inputs(
    M: int,
    N: int,
    K: int,
    dtype: torch.dtype,
    group_size: int | None,
    with_bias: bool,
):
    x, w, w_scale, bias = generate_inputs(
        M,
        N,
        K,
        dtype=dtype,
        group_size=group_size,
        with_bias=with_bias,
    )
    y = torch.empty((M, N), dtype=dtype, device=x.device)
    return x, w, w_scale, bias, y


def bench_gemm_fn(
    bencher: RotatingBufferBench,
    M: int,
    N: int,
    K: int,
    metric: str,
    group_size: int | None = None,
    with_bias: bool = False,
    num_ksplit: int | None = None,
):
    c_dtype = torch.bfloat16
    _p_gen = functools.partial(
        _generate_bench_inputs,
        M,
        N,
        K,
        dtype=c_dtype,
        group_size=group_size,
        with_bias=with_bias,
    )
    _out_vals_keys = ["x", "w", "w_scale", "bias", "y"]
    config = None
    if num_ksplit is not None:
        config = {
            "BLOCK_SIZE_M": 16,
            "BLOCK_SIZE_N": 64,
            "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 1,
            "num_warps": 4,
            "num_stages": 2,
            "waves_per_eu": 2,
            "matrix_instr_nonkdim": 16,
            "cache_modifier": None,
            "NUM_KSPLIT": num_ksplit,
        }
    kernel_fn = functools.partial(gemm_a16w8, dtype=c_dtype, config=config)

    rot_bufs = bencher.build_pool([_p_gen], [_out_vals_keys])

    flops = 2.0 * M * N * K
    mem_read = (M * K) * rot_bufs[0]["x"].element_size() + (N * K) * rot_bufs[0][
        "w"
    ].element_size()
    mem_write = (M * N) * rot_bufs[0]["y"].element_size()
    mem = mem_read + mem_write

    ms = bencher.bench(kernel_fn)

    if metric == "time":
        return ms
    elif metric == "throughput":
        return flops / ms * 1e-9
    elif metric == "bandwidth":
        return mem / (ms * 1e-3) * 1e-9
    else:
        raise ValueError("Unknown metric: " + metric)


def run_shape_benchmark(args):
    benchmark = get_shape_benchmark_object(get_caller_name_no_ext(), args)
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )

    @triton.testing.perf_report([benchmark])
    def bench_fn(M, N, K, metric, model_name=None, **kwargs):
        N = math.ceil(N / args.tp)
        return bench_gemm_fn(
            bencher,
            M,
            N,
            K,
            metric,
            group_size=args.group_size,
            with_bias=args.bias,
            num_ksplit=args.num_ksplit,
        )

    bench_fn.run(save_path="." if args.o else None, print_data=True)


def run_benchmark(args, defaults):
    run_shape_benchmark(args)


def parse_args(args=None):
    parser = get_parser(kernel_name="A16W8 GEMM")
    parser = add_argparse_ff(parser)
    parser.add_argument(
        "--group-size",
        type=int,
        default=None,
        help="Groupwise-K quantization group size (default: per-channel)",
    )
    parser.add_argument(
        "--bias",
        action="store_true",
        help="Include bias vector",
    )
    parser.add_argument(
        "--num-ksplit",
        type=int,
        default=None,
        help="Optional explicit NUM_KSPLIT override for split-K benchmarking",
    )
    return get_ff_args(parser, args=args)


def main(args=None):
    parsed_args, defaults = parse_args(args=args)
    if parsed_args.print_vgpr:
        print("Retrieving VGPR usage for Triton kernels...")
        fun = lambda: run_benchmark(parsed_args, defaults)
        print_vgpr(fun, get_caller_name_no_ext())
        return
    run_benchmark(parsed_args, defaults)


if __name__ == "__main__":
    main()
