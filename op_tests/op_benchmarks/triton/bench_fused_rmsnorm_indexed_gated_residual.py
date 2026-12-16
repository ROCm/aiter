# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Benchmark fused RMSNorm + indexed gate + residual against eager PyTorch."""

import functools
import sys

import torch
import triton

from aiter.ops.triton.fusions.fused_rmsnorm_indexed_gated_residual import (
    fused_rmsnorm_indexed_gated_residual,
)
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
from op_tests.triton_tests.fusions.test_fused_rmsnorm_indexed_gated_residual import (
    make,
)

_PROVIDERS = ("fused", "eager")
# [M, N] arrays moved: fused reads residual and x and writes out. Eager also
# writes the RMSNorm output and gathered gate, then writes/re-reads the gated
# product before the residual add. Weight and gate tables are cache-resident.
_ARRAYS = {"fused": 3, "eager": 9}
_HIDDEN = 3840
_TOKENS = (256, 1024, 4096, 16384)
_OUT_VAL_KEYS = ["residual", "x", "weight", "gate", "indices", "out"]


def _generate_pool_inputs(M, N, G, scattered):
    residual, x, weight, gate, indices = make(
        M, N, G, torch.bfloat16, "cuda", runs=not scattered
    )
    out = torch.empty_like(residual)
    return residual, x, weight, gate, indices, out


def _eager_fn(residual, x, weight, gate, indices, out, **_):
    normed = torch.nn.functional.rms_norm(x, (x.shape[-1],), weight, 1e-5)
    return residual + gate[indices] * normed


def _fused_fn(residual, x, weight, gate, indices, out, **_):
    return fused_rmsnorm_indexed_gated_residual(
        residual, x, weight, gate, indices, out=out
    )


def bench_fn_impl(bencher, M, N, provider, metric, args):
    generate = functools.partial(_generate_pool_inputs, M, N, args.G, args.scattered)
    buffers = bencher.build_pool([generate], [_OUT_VAL_KEYS])
    memory = _ARRAYS[provider] * M * N * buffers[0]["residual"].element_size()
    kernel = _fused_fn if provider == "fused" else _eager_fn
    milliseconds = bencher.bench(kernel)
    if metric == "time":
        return milliseconds * 1000
    if metric == "bandwidth":
        return memory / (milliseconds * 1e-3) * 1e-9
    raise ValueError(f"unknown metric {metric}")


def run_benchmark(args):
    providers = _PROVIDERS if args.provider == "all" else (args.provider,)
    metrics = ("time", "bandwidth") if args.metric == "all" else (args.metric,)
    line_values = [
        f"{provider}_{metric}" for metric in metrics for provider in providers
    ]
    x_values = (
        [(args.M, args.N)] if args.M else [(tokens, args.N) for tokens in _TOKENS]
    )
    benchmark = triton.testing.Benchmark(
        x_names=["M", "N"],
        x_vals=x_values,
        line_arg="provider",
        line_vals=line_values,
        line_names=line_values,
        styles=[("red", "-"), ("blue", "-"), ("green", "-"), ("yellow", "-")][
            : len(line_values)
        ],
        ylabel="",
        plot_name=get_caller_name_no_ext()
        + ("_scattered" if args.scattered else "_runs"),
        args={},
    )
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )

    @triton.testing.perf_report([benchmark])
    def bench_fn(M, N, provider):
        name, metric = provider.rsplit("_", 1)
        return bench_fn_impl(bencher, M, N, name, metric, args)

    bench_fn.run(save_path="." if args.o else None, print_data=True)


def parse_args():
    parser = get_parser(kernel_name="fused RMSNorm indexed gated residual")
    parser.add_argument("-M", type=int, default=None, help="Number of tokens")
    parser.add_argument("-N", type=int, default=_HIDDEN, help="Hidden size")
    parser.add_argument("-G", type=int, default=3, help="Gate table rows")
    parser.add_argument(
        "--scattered",
        action="store_true",
        help="Random index per token instead of runs of one index",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="all",
        choices=[*_PROVIDERS, "all"],
    )
    override_parser_action(
        parser,
        action="--metric",
        choices=["all", "time", "bandwidth"],
        default="all",
    )
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--rep", type=int, default=100)
    parser.add_argument("-print_vgpr", action="store_true", default=False)
    parser.add_argument("-o", action="store_true", default=False)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.print_vgpr:
        print_vgpr(lambda: run_benchmark(args), get_caller_name_no_ext())
        return 0
    run_benchmark(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
