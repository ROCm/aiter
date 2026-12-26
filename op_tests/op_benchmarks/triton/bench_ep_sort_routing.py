# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Benchmark for ep_sort_routing, the expert-parallel sort, for each backend.

The inputs are the dispatched rows of one rank: the global top-k ids and
weights of M tokens and the expert map of the rank.

Usage (from the repository root):
  python op_tests/op_benchmarks/triton/bench_ep_sort_routing.py
  python op_tests/op_benchmarks/triton/bench_ep_sort_routing.py --experts 384 --ep 8
  python op_tests/op_benchmarks/triton/bench_ep_sort_routing.py --backend gluon -M 1 4096
  python op_tests/op_benchmarks/triton/bench_ep_sort_routing.py --skew --dst-row
"""

import functools
import sys

import triton

from aiter.ops.triton.moe.moe_routing.routing import ep_sort_routing
from aiter.ops.triton.utils._triton.arch_info import get_arch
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
from op_tests.triton_tests.moe.moe_routing.test_ep_sort_routing import (
    generate_ep_sort_routing_inputs,
)

# The argument names of ep_sort_routing, in the order of the generator output.
_FIELDS = [
    "dispatch_weights",
    "dispatch_ids",
    "expert_map",
    "num_local_experts",
    "num_local_tokens",
    "M",
    "topk",
    "n_gates",
    "expt_data_bufs",
    "ep_scatter_geometry",
]
_GLUON_ARCHS = ("gfx1250", "gfx1250-strict")


def bench_ep_sort_routing_fn(bencher, M, backend, args):
    gen = functools.partial(
        generate_ep_sort_routing_inputs,
        M,
        args.experts,
        args.topk,
        args.ep,
        rank=args.rank,
        n_pad_rows=min(args.pad_rows, M),
        with_geometry=args.dst_row,
        skew=args.skew,
    )
    bencher.build_pool([gen], [_FIELDS])
    ms = bencher.bench(functools.partial(ep_sort_routing, backend=backend))
    return ms * 1000.0


def run_benchmark(args):
    if args.backend is not None:
        backends = [args.backend]
    elif get_arch() in _GLUON_ARCHS:
        backends = ["triton", "gluon"]
    else:
        backends = ["triton"]

    benchmark = triton.testing.Benchmark(
        x_names=["M"],
        x_vals=args.M,
        line_arg="backend",
        line_vals=backends,
        line_names=backends,
        styles=[("red", "-"), ("blue", "-")][: len(backends)],
        ylabel="Time (us)",
        plot_name=get_caller_name_no_ext()
        + f"_E{args.experts}_k{args.topk}_ep{args.ep}",
        args={},
    )
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )

    @triton.testing.perf_report([benchmark])
    def bench_fn(M, backend):
        return bench_ep_sort_routing_fn(bencher, M, backend, args)

    bench_fn.run(save_path="." if args.o else None, print_data=True)


def parse_args():
    parser = get_parser(kernel_name="ep_sort_routing")
    override_parser_action(parser, action="--metric", choices=["time"], default="time")
    parser.add_argument(
        "-M",
        type=int,
        nargs="+",
        default=[1, 8, 32, 128, 512, 2048, 8192, 16384],
        help="Received rows (tokens) of the rank",
    )
    parser.add_argument(
        "--experts", type=int, default=256, help="Experts of all EP ranks"
    )
    parser.add_argument("--topk", type=int, default=8, help="Experts per token")
    parser.add_argument("--ep", type=int, default=8, help="Expert-parallel ranks")
    parser.add_argument("--rank", type=int, default=0, help="Rank to measure")
    parser.add_argument(
        "--pad-rows",
        type=int,
        default=0,
        help="Dead rows at the end of the batch (num_local_tokens = M - pad-rows)",
    )
    parser.add_argument(
        "--dst-row",
        action="store_true",
        default=False,
        help="Also make the EP combine-scatter map (EpScatterGeometry)",
    )
    parser.add_argument(
        "--skew",
        action="store_true",
        default=False,
        help="Send most gates to 4 experts of rank 0",
    )
    parser.add_argument(
        "-print_vgpr",
        action="store_true",
        default=False,
        help="Print VGPR usage for Triton kernels",
    )
    parser.add_argument(
        "-o", action="store_true", default=False, help="Write results to a CSV file"
    )
    args = parser.parse_args()
    assert args.experts % args.ep == 0, "--experts must be a multiple of --ep"
    assert 0 <= args.rank < args.ep, "--rank must be in [0, --ep)"
    return args


def main():
    args = parse_args()
    if args.print_vgpr:
        print("Retrieving VGPR usage for ep_sort_routing kernels...")
        print_vgpr(lambda: run_benchmark(args), get_caller_name_no_ext())
        return 0
    run_benchmark(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
