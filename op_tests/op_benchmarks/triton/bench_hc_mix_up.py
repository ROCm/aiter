# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Benchmark for hc_mix_up: the hyper-connection up projection with the gated
branch mean (gfx950 Gluon).

The default shape is Qwen3.8-Flash-Next: 4 streams of 2560 at rank 320.

Usage:
    python op_tests/op_benchmarks/triton/bench_hc_mix_up.py
    python op_tests/op_benchmarks/triton/bench_hc_mix_up.py -M 1024 --metric bandwidth
"""

import functools
import sys

import torch
import triton

from aiter import logger
from aiter.ops.triton.fusions.hc_mix_up import hc_mix_up, hc_mix_up_supported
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

arg_to_torch_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}

# Decode, MTP verify batches and prefill chunks of Qwen3.8-Flash-Next.
_ROWS = (1, 16, 64, 128, 160, 193, 256, 512, 1024, 2048, 4096, 7211, 8192)


def _generate_inputs(M, hc, hidden, rank, dtype):
    act = torch.randn((M, rank), dtype=dtype, device="cuda")
    up_weight = 0.1 * torch.randn((hc * hidden, rank), dtype=dtype, device="cuda")
    normed = torch.randn((M, hc * hidden), dtype=dtype, device="cuda")
    out = torch.empty((M, hidden), dtype=dtype, device="cuda")
    return act, up_weight, normed, out


def _bench_hc_mix_up(bencher, M, hc, hidden, rank, dtype):
    gen = functools.partial(_generate_inputs, M, hc, hidden, rank, dtype)
    rot_bufs = bencher.build_pool([gen], [["act", "up_weight", "normed", "out"]])
    sample = rot_bufs[0]
    ok, reason = hc_mix_up_supported(
        sample["act"], sample["up_weight"], sample["normed"], hc
    )
    if not ok:
        logger.warning("hc_mix_up does not take this shape: %s", reason)
        return float("nan")

    def _run(act, up_weight, normed, out):
        hc_mix_up(act, up_weight, normed, hc, out=out)

    return bencher.bench(_run)


def bench_hc_mix_up_fn(M, metric, args):
    dtype = arg_to_torch_dtype[args.dtype]
    hc, hidden, rank = args.hc, args.hidden, args.rank
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )
    ms = _bench_hc_mix_up(bencher, M, hc, hidden, rank, dtype)
    size = torch.finfo(dtype).bits // 8
    flops = 2 * M * hc * hidden * rank
    mem = (M * rank + hc * hidden * rank + M * hc * hidden + M * hidden) * size
    if metric == "time":
        return ms * 1000  # us
    if metric == "throughput":
        return flops / (ms * 1e-3) * 1e-12  # TFLOPS
    if metric == "bandwidth":
        return mem / (ms * 1e-3) * 1e-9  # GB/s
    raise ValueError(f"unknown metric {metric}")


def run_benchmark(args):
    unit = {"time": "us", "throughput": "TFLOPS", "bandwidth": "GB/s"}[args.metric]
    benchmark = triton.testing.Benchmark(
        x_names=["M"],
        x_vals=[args.M] if args.M else list(_ROWS),
        line_arg="provider",
        line_vals=["hc_mix_up"],
        line_names=["hc_mix_up"],
        styles=[("red", "-")],
        ylabel=unit,
        plot_name=get_caller_name_no_ext()
        + f"_hc{args.hc}_h{args.hidden}_r{args.rank}_{args.dtype}",
        args={},
    )

    @triton.testing.perf_report([benchmark])
    def bench_fn(M, provider):
        return bench_hc_mix_up_fn(M, args.metric, args)

    bench_fn.run(save_path="." if args.o else None, print_data=True)


def parse_args():
    parser = get_parser(kernel_name="hc_mix_up")
    parser.add_argument("-M", type=int, default=None, help="Number of rows (tokens)")
    parser.add_argument("--hc", type=int, default=4, help="Number of branches")
    parser.add_argument("--hidden", type=int, default=2560, help="Hidden size")
    parser.add_argument("--rank", type=int, default=320, help="Low rank of up_weight")
    parser.add_argument(
        "--dtype", type=str, default="bf16", choices=list(arg_to_torch_dtype)
    )
    override_parser_action(
        parser,
        action="--metric",
        choices=["time", "throughput", "bandwidth"],
        default="time",
    )
    parser.add_argument(
        "-print_vgpr",
        action="store_true",
        default=False,
        help="Print VGPR usage for the Gluon kernel",
    )
    parser.add_argument(
        "-o", action="store_true", default=False, help="Write results to a CSV file"
    )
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
