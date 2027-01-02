# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Time of fused_qk_norm_mrope_cache for 4 Q + 1 K heads and 16 Q + 2 K heads."""

import torch
import triton

from aiter.ops.triton.fusions.fused_qk_norm_mrope import fused_qk_norm_mrope_cache
from op_tests.op_benchmarks.triton.utils.argparse import (
    get_do_bench_graph_kwargs,
    get_parser,
    get_rot_bufs_kwargs,
    override_parser_action,
)
from op_tests.op_benchmarks.triton.utils.benchmark_utils import get_caller_name_no_ext
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)
from op_tests.triton_tests.fusions.test_fused_qk_norm_mrope import (
    make_cache_inputs,
)

TOKEN_COUNTS = [1, 16, 64, 256, 1024, 4096, 16384]
HEAD_COUNTS = [(4, 1), (16, 2)]
MROPE_SECTION = [11, 11, 10]
# A call reads a few rows of cos and sin: all calls share one table.
TABLE_KEYS = ["cos", "sin"]
KEYS = [
    "q",
    "k",
    "q_weight",
    "k_weight",
    "eps",
    "positions",
    "mrope_section",
    "v",
    "slot_mapping",
    "k_cache",
    "v_cache",
]


def run_benchmark(args):
    if args.shape is not None:
        x_vals = [list(args.shape)]
    else:
        x_vals = [[t, hq, hk] for hq, hk in HEAD_COUNTS for t in TOKEN_COUNTS]
    ylabel = "Time_(us)" if args.metric == "time" else "Bandwidth_(GB/s)"
    benchmark = triton.testing.Benchmark(
        x_names=["T", "Hq", "Hk"],
        x_vals=x_vals,
        line_arg="unit",
        line_vals=[ylabel],
        line_names=[""],
        styles=[("green", "-")],
        ylabel=ylabel,
        plot_name=get_caller_name_no_ext(),
        args={"metric": args.metric},
    )
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )

    @triton.testing.perf_report([benchmark])
    def bench_fused_qk_norm_mrope_cache(T, Hq, Hk, metric, **kwargs):
        def gen():
            inputs = make_cache_inputs(T, Hq, Hk, MROPE_SECTION)
            # Every token has a slot: the bandwidth counts one cache row per token.
            num_blocks, _, _, block, _ = inputs["k_cache"].shape
            slots = torch.randperm(num_blocks * block, device="cuda")
            inputs["slot_mapping"] = slots[:T]
            return tuple(inputs[key] for key in KEYS)

        def gen_tables():
            inputs = make_cache_inputs(1, Hq, Hk, MROPE_SECTION)
            return tuple(inputs[key] for key in TABLE_KEYS)

        torch.manual_seed(0)
        bencher.build_pool([gen], [KEYS], [gen_tables], [TABLE_KEYS])
        ms = bencher.bench(fused_qk_norm_mrope_cache)
        if metric == "time":
            return ms * 1e3
        # Q and K rows in and out, V in, K and V to the cache (bf16), and the 3 positions.
        mem = 2 * T * (Hq + Hk) * 256 * 2 + 3 * T * Hk * 256 * 2 + 3 * T * 8
        return mem / (ms * 1e-3) * 1e-9

    bench_fused_qk_norm_mrope_cache.run(
        save_path="." if args.o else None, print_data=True
    )


def parse_args(args: list[str] | None = None):
    parser = get_parser(kernel_name="fused_qk_norm_mrope_cache")
    parser.add_argument(
        "--shape",
        type=int,
        nargs=3,
        metavar=("T", "Hq", "Hk"),
        help="tokens, Q heads and K heads to benchmark",
    )
    override_parser_action(
        parser, action="--metric", choices=["time", "bandwidth"], default="time"
    )
    parser.add_argument(
        "-o", action="store_true", help="Write performance results to CSV file"
    )
    return parser.parse_args(args=args)


def main(args: list[str] | None = None) -> None:
    run_benchmark(parse_args(args=args))


if __name__ == "__main__":
    main()
