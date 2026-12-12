#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Fused MORI receive routing against the Megatron eager chain.

Device time only. The fused op also replaces five eager launches with one, so
its host-side saving does not appear in these graph-replay numbers.
"""

import functools
import sys

import torch
import triton

from aiter.ops.triton.moe.mori_recv_routing import mori_recv_local_routing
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
from op_tests.triton_tests.moe.moe_routing.test_mori_recv_routing import (
    generate_mori_recv_routing_inputs,
)

# Qwen3-30B-A3B EP4 receive buffers, plus a small shape for launch overhead.
_DEFAULT_SHAPES = [(16384, 8, 32), (4096, 8, 32), (1024, 2, 8)]


def _eager(indices, num_valid, local_start, num_local):
    """Megatron MoriDispatch.forward receive-side post-processing."""
    rows = torch.arange(indices.shape[0], device=indices.device).unsqueeze(1)
    valid_rows = rows < num_valid.flatten()[0]
    is_local = (indices >= local_start) & (indices < local_start + num_local)
    local = (indices - local_start).to(torch.int64)
    local = torch.where(is_local & valid_rows, local, torch.full_like(local, -1))
    shifted = (local + 1).reshape(-1)
    counts = torch.zeros(num_local + 1, dtype=torch.long, device=indices.device)
    counts.scatter_add_(0, shifted, torch.ones_like(shifted))
    return local, counts[1:]


def _bench_fn(bencher, rows, topk, num_local, metric, provider):
    local_start = num_local  # a middle rank, so the local window is not the first
    generator = functools.partial(
        generate_mori_recv_routing_inputs, rows, topk, num_local, rows * 3 // 4
    )
    rot_bufs = bencher.build_pool([generator], [["indices", "num_valid"]])

    if provider == "fused":

        def call(indices, num_valid):
            return mori_recv_local_routing(
                indices, num_valid, local_start, num_local
            )

    else:

        def call(indices, num_valid):
            return _eager(indices, num_valid, local_start, num_local)

    ms = bencher.bench(call)

    indices = rot_bufs[0]["indices"]
    elements = indices.numel()
    # Fused: read the int32/int64 ids once, write int64 local ids, plus a
    # per-expert histogram. Eager materializes four extra full-size temporaries.
    traffic = elements * (indices.element_size() + 8)
    if provider == "eager":
        traffic += 4 * elements * 8

    if metric == "time":
        return ms
    if metric == "bandwidth":
        return traffic / (ms * 1e-3) * 1e-9
    raise ValueError(
        f"{metric} is not defined for a routing op; use --metric time or bandwidth"
    )


def run_benchmark(args):
    shapes = [tuple(args.routing_shape)] if args.routing_shape else _DEFAULT_SHAPES
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )
    unit = "Time_(ms)" if args.metric == "time" else "Bandwidth_(GB/s)"
    benchmark = triton.testing.Benchmark(
        x_names=["rows", "topk", "num_local"],
        x_vals=[list(shape) for shape in shapes],
        line_arg="provider",
        line_vals=["eager", "fused"],
        line_names=["Megatron eager chain", "fused routing"],
        ylabel=unit,
        plot_name=get_caller_name_no_ext(),
        args={"metric": args.metric},
    )

    @triton.testing.perf_report([benchmark])
    def bench(rows, topk, num_local, metric, provider, **kwargs):
        return _bench_fn(bencher, rows, topk, num_local, metric, provider)

    bench.run(save_path="." if args.o else None, print_data=True)


def parse_args(args: list[str] | None = None):
    parser = get_parser("Fused MORI receive-side local routing")
    # Integer routing has no useful FLOP count, so the default is bandwidth.
    override_parser_action(parser, action="--metric", default="bandwidth")
    parser.add_argument(
        "-o", action="store_true", default=False, help="Write the plot to the CWD."
    )
    parser.add_argument(
        "--routing-shape",
        type=int,
        nargs=3,
        metavar=("ROWS", "TOPK", "NUM_LOCAL"),
        help="One receive shape instead of the default sweep.",
    )
    return parser.parse_known_args(args)[0]


def main(args: list[str] | None = None):
    if not torch.cuda.is_available():
        print("CUDA is required")
        sys.exit()
    run_benchmark(parse_args(args))


if __name__ == "__main__":
    main()
