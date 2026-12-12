# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Benchmark the full MoE routing (``routing``): scores, top-k and the expert sort.

It covers the three router flavors of the supported models:

* ``softmax``: plain softmax top-k (Qwen3.5).
* ``sigmoid``: sigmoid scores, selection bias, renorm and scale (Kimi-K3).
* ``sqrtsoftplus``: DeepSeek-V4 router, with selection bias, renorm and scale.

Example::

    python bench_moe_routing.py -M 4096 -N 256 --topk 6 --score-mode sqrtsoftplus \\
        --bias --renorm --routed-scaling-factor 1.5
"""

import functools
import sys

import torch
import triton

from aiter.ops.triton.moe.moe_routing.routing import routing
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

DEVICE = "cuda"

arg_to_torch_dtype = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
}

SCORE_MODES = ("softmax", "sigmoid", "sqrtsoftplus")
_POOL_KEYS = ["logits"]
_DEFAULT_TOKENS = (1, 8, 64, 512, 4096, 16384)


def _generate_logits(M: int, N: int, dtype: torch.dtype) -> tuple[torch.Tensor]:
    return (torch.randn(M, N, device=DEVICE, dtype=dtype),)


def bench_routing_fn(M, N, topk, args) -> float:
    """Return the mean latency of one ``routing`` call in ms."""
    dtype = arg_to_torch_dtype[args.dtype]
    bias = None
    if args.bias:
        if args.score_mode == "softmax":
            raise SystemExit("--bias needs --score-mode sigmoid or sqrtsoftplus")
        # The kernel takes an fp32 bias with one value for each expert.
        bias = torch.randn(N, device=DEVICE, dtype=torch.float32)

    if args.score_mode == "softmax":
        # score_mode=None is the flat top-k path. Softmax runs inside the top-k.
        def _run(logits):
            return routing(logits, topk)

    else:

        def _run(logits):
            return routing(
                logits,
                topk,
                score_mode=args.score_mode,
                bias=bias,
                renorm=args.renorm,
                routed_scaling_factor=args.routed_scaling_factor,
            )

    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )
    bencher.build_pool([functools.partial(_generate_logits, M, N, dtype)], [_POOL_KEYS])
    return bencher.bench(_run)


def get_benchmark_shapes(args):
    """Return [(M, N, topk), ...] for the current CLI args."""
    tokens = [args.M] if args.M else list(_DEFAULT_TOKENS)
    return [(m, args.N, args.topk) for m in tokens]


def run_benchmark(args):
    benchmark = triton.testing.Benchmark(
        x_names=["M", "N", "topk"],
        x_vals=get_benchmark_shapes(args),
        line_arg="provider",
        line_vals=["triton"],
        line_names=["Triton"],
        styles=[("green", "-")],
        ylabel="Time (ms)",
        plot_name=get_caller_name_no_ext() + f"_{args.score_mode}_{args.dtype}",
        args={},
    )

    @triton.testing.perf_report([benchmark])
    def bench_fn(M, N, topk, provider):
        return bench_routing_fn(M, N, topk, args)

    bench_fn.run(save_path="." if args.o else None, print_data=True)


def parse_args(args: list[str] | None = None):
    parser = get_parser(kernel_name="MoE routing")
    parser.add_argument(
        "-M", type=int, default=None, help="Number of tokens (default: a sweep)"
    )
    parser.add_argument(
        "-N", type=int, default=256, help="Number of experts (router logits width)"
    )
    parser.add_argument("--topk", type=int, default=8, help="Experts for each token")
    parser.add_argument(
        "--score-mode",
        type=str,
        default="softmax",
        choices=list(SCORE_MODES),
        help="Router score function",
    )
    parser.add_argument(
        "--bias",
        action="store_true",
        help="Add an fp32 selection bias (sigmoid and sqrtsoftplus only)",
    )
    parser.add_argument(
        "--renorm",
        action="store_true",
        help="Renormalize the selected weights to sum to 1 (sigmoid and sqrtsoftplus)",
    )
    parser.add_argument(
        "--routed-scaling-factor",
        type=float,
        default=1.0,
        help="Scale of the selected weights (sigmoid and sqrtsoftplus)",
    )
    parser.add_argument(
        "--dtype", type=str, default="fp32", choices=list(arg_to_torch_dtype)
    )
    override_parser_action(parser, action="--metric", choices=["time"], default="time")
    parser.add_argument(
        "-print_vgpr",
        action="store_true",
        default=False,
        help="Print VGPR usage for Triton kernels",
    )
    parser.add_argument(
        "-o", action="store_true", default=False, help="Write results to a CSV file"
    )
    return parser.parse_args(args=args)


def main(args: list[str] | None = None):
    args = parse_args(args)
    if args.print_vgpr:
        print("Retrieving VGPR usage for MoE routing Triton kernels...")
        print_vgpr(lambda: run_benchmark(args), get_caller_name_no_ext())
        return 0
    run_benchmark(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
