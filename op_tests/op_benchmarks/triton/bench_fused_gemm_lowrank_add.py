# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import functools

import triton

from aiter.ops.triton.gemm.fused.fused_gemm_lowrank_add import fused_gemm_lowrank_add
from op_tests.op_benchmarks.triton.utils.argparse import (
    get_do_bench_graph_kwargs,
    get_parser,
    get_rot_bufs_kwargs,
)
from op_tests.op_benchmarks.triton.utils.benchmark_utils import get_caller_name_no_ext
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)
from op_tests.triton_tests.gemm.fused.test_fused_gemm_lowrank_add import (
    generate_fused_gemm_lowrank_add_inputs,
)

X_NAMES = ["M", "N", "K", "rank", "groups", "mxfp8"]


def get_x_vals(M=None):
    """Projections of DeepSeek-V4.1 with rank-16 adapters on one of 8 GPUs, and
    wo_a on one GPU. Two fused projections have rank 32."""
    projections = [
        (1792, 5120, 32, 1, True),  # wq_a + wkv
        (4096, 1280, 16, 1, True),  # wq_b
        (1024, 4096, 16, 1, True),  # wo_a, one head group
        (1024, 4096, 16, 8, True),  # wo_a, eight head groups
        (5120, 1024, 16, 1, False),  # wo_b
        (640, 5120, 32, 1, True),  # shared expert gate and up
        (5120, 320, 16, 1, True),  # shared expert down
    ]
    m_vals = [8, 64, 4096] if M is None else [M]
    # M counts the rows of all groups.
    return [(m, *p) for m in m_vals for p in projections if m % p[3] == 0]


def bench_fn(bencher, M, N, K, rank, groups, mxfp8, provider):
    """Time in us of one call."""
    generate = functools.partial(
        generate_fused_gemm_lowrank_add_inputs, M, N, K, rank, bool(mxfp8), groups
    )
    bencher.build_pool([generate], [["x", "x_scale", "a", "b", "out"]])
    # The calls change out. A scale near zero keeps the values finite.
    fn = functools.partial(fused_gemm_lowrank_add, scale=1e-3, groups=groups)
    return bencher.bench(fn) * 1e3


def main():
    parser = get_parser("low-rank GEMM add")
    parser.add_argument("-M", type=int, help="time only this number of rows")
    parser.add_argument(
        "--shape", type=int, nargs=6, metavar=tuple(X_NAMES), help="one shape"
    )
    parser.add_argument("-o", action="store_true", help="write a CSV file")
    args = parser.parse_args()

    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )
    benchmark = triton.testing.Benchmark(
        x_names=X_NAMES,
        x_vals=[tuple(args.shape)] if args.shape else get_x_vals(args.M),
        line_arg="provider",
        line_vals=["triton"],
        line_names=["triton"],
        styles=[("green", "-")],
        ylabel="us",
        plot_name=get_caller_name_no_ext(),
        args={},
    )
    run = triton.testing.perf_report([benchmark])(functools.partial(bench_fn, bencher))
    run.run(save_path="." if args.o else None, print_data=True)


if __name__ == "__main__":
    main()
