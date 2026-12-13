# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Benchmark the shared-pages FP8 paged MQA logits kernel.

The default shape is one Step-5 CSA prefill indexer chunk: 4096 query rows
that share one page table, with causal lengths up to 8000 keys.
"""

import functools

import torch
import triton

from aiter.ops.triton.attention.pa_mqa_logits_shared_pages import (
    pa_mqa_logits_shared_pages,
)
from op_tests.op_benchmarks.triton.utils.argparse import (
    get_do_bench_graph_kwargs,
    get_parser,
    get_rot_bufs_kwargs,
    override_parser_action,
)
from op_tests.op_benchmarks.triton.utils.benchmark_utils import (
    get_caller_name_no_ext,
)
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)
from op_tests.triton_tests.attention.test_pa_mqa_logits_shared_pages import (
    make_inputs,
)


def _generate_bench_inputs(rows, keys, heads, head_dim, page_size, layout):
    q, kv_cache, weights, lengths, block_tables = make_inputs(
        rows, 1, heads, page_size, keys, layout, head_dim=head_dim
    )
    out = torch.empty((rows, keys), dtype=torch.float32, device="cuda")
    return q, kv_cache, weights, out, lengths, block_tables, keys


def run_benchmark(args):
    x_names = ["rows", "keys", "heads", "head_dim", "page_size", "layout"]
    x_vals = [
        [args.rows, args.keys, args.heads, args.head_dim, args.page_size, args.layout]
    ]
    ylabel = {"time": "Time (ms)", "throughput": "TFLOPS"}[args.metric]
    benchmark = triton.testing.Benchmark(
        x_names=x_names,
        x_vals=x_vals,
        line_arg="unit",
        line_vals=[ylabel],
        line_names=[ylabel],
        styles=[("green", "-")],
        ylabel=ylabel,
        plot_name=get_caller_name_no_ext(),
        args={"metric": args.metric},
    )

    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )

    @triton.testing.perf_report([benchmark])
    def bench_pa_mqa_logits_shared_pages(
        rows, keys, heads, head_dim, page_size, layout, metric, **kwargs
    ):
        _p_gen = functools.partial(
            _generate_bench_inputs, rows, keys, heads, head_dim, page_size, layout
        )
        _out_vals_keys = [
            "q_fp8",
            "kv_cache",
            "weights",
            "out_logits",
            "context_lens",
            "kv_indices",
            "max_model_len",
        ]
        rot_bufs = bencher.build_pool([_p_gen], [_out_vals_keys])
        ms = bencher.bench(pa_mqa_logits_shared_pages)
        if metric == "time":
            return ms
        flops = 2.0 * heads * head_dim * rot_bufs[0]["context_lens"].sum().item()
        return flops / ms * 1e-9

    bench_pa_mqa_logits_shared_pages.run(
        save_path="." if args.o else None, print_data=True
    )


def main():
    parser = get_parser(kernel_name="Shared-pages Paged MQA Logits")
    parser.add_argument("--rows", type=int, default=4096, help="query rows")
    parser.add_argument("--keys", type=int, default=8000, help="max_model_len")
    parser.add_argument("--heads", type=int, choices=[4, 8, 16], default=8)
    parser.add_argument("--head-dim", type=int, choices=[128, 256], default=256)
    parser.add_argument("--page-size", type=int, default=32)
    parser.add_argument(
        "--layout",
        choices=["shared", "mixed", "distinct"],
        default="shared",
        help="page mapping of the rows, see make_inputs in the unit test",
    )
    parser.add_argument(
        "-o", action="store_true", help="Write performance results to CSV file"
    )
    override_parser_action(
        parser, action="--metric", choices=["time", "throughput"], default="time"
    )
    run_benchmark(parser.parse_args())


if __name__ == "__main__":
    main()
