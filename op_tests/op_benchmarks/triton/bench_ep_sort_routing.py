# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Benchmark ep_sort_routing: the expert sort of the rows that an expert-parallel
all-to-all dispatched. The default token counts cover every path of the EP-SORT table
of the arch (one CTA, two kernels, two kernels with the join)."""

import functools

import torch
import triton

from aiter.ops.triton.moe.moe_routing.routing import EpScatterGeometry, ep_sort_routing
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
from op_tests.triton_tests.moe.moe_routing.test_moe_routing import ep_sort_inputs

TOKENS = [1, 4, 16, 64, 128, 512, 4096, 16384, 262208]
_POOL_KEYS = [
    "dispatch_weights",
    "dispatch_ids",
    "expert_map",
    "num_local_tokens",
    "src_token_map",
    "expt_data_bufs",
    "_",
]


def benchmark(args):
    n_local = args.experts // args.ep
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )
    config = triton.testing.Benchmark(
        x_names=["tokens"],
        x_vals=args.tokens,
        line_arg="metric",
        line_vals=["time"],
        line_names=["time (us)"],
        styles=[("green", "-")],
        ylabel="us",
        plot_name=get_caller_name_no_ext(),
        args={},
    )

    @triton.testing.perf_report([config])
    def _run(tokens, metric):
        # Every row is live: the all-to-all delivered `tokens` rows.
        gen = functools.partial(
            ep_sort_inputs,
            tokens,
            args.topk,
            tokens,
            args.experts,
            n_local,
            args.max_tokens_per_rank,
        )
        bencher.build_pool([gen], [_POOL_KEYS])

        def fn(
            dispatch_weights,
            dispatch_ids,
            expert_map,
            num_local_tokens,
            src_token_map,
            expt_data_bufs,
        ):
            geometry = EpScatterGeometry(
                src_token_map,
                args.max_tokens_per_rank,
                args.max_tokens_per_rank * args.topk,
            )
            ep_sort_routing(
                dispatch_weights,
                dispatch_ids,
                expert_map,
                n_local,
                num_local_tokens,
                tokens,
                args.topk,
                tokens * args.topk,
                expt_data_bufs,
                geometry,
            )

        return bencher.bench(fn) * 1e3

    _run.run(save_path="." if args.o else None, print_data=True, show_plots=False)


def parse_args():
    parser = get_parser(kernel_name="expert-parallel sort routing")
    parser.add_argument("--tokens", type=positive_int, nargs="+", default=TOKENS)
    parser.add_argument("--experts", type=positive_int, default=256)
    parser.add_argument("--ep", type=positive_int, default=4)
    parser.add_argument("--topk", type=positive_int, default=8)
    parser.add_argument("--max-tokens-per-rank", type=positive_int, default=4096)
    override_parser_action(parser, action="--metric", choices=["time"], default="time")
    parser.add_argument("-o", action="store_true", default=False)
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(0)
    benchmark(args)


if __name__ == "__main__":
    main()
