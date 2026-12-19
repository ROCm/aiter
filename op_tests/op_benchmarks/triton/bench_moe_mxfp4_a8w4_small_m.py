# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Benchmark the small-M MXFP4 MoE forward with MXFP8 activations (Gluon
moe_mxfp4_a8w4_small_m, gfx950)."""

import functools
import itertools

import triton

from aiter.ops.triton.moe.moe_mxfp4_a8w4_small_m import moe_mxfp4_a8w4_small_m
from op_tests.op_benchmarks.triton.utils.argparse import (
    get_do_bench_graph_kwargs,
    get_parser,
    get_rot_bufs_kwargs,
)
from op_tests.op_benchmarks.triton.utils.benchmark_utils import get_caller_name_no_ext
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)
from op_tests.triton_tests.moe.test_moe_mxfp4_a8w4_small_m import (
    generate_moe_mxfp4_a8w4_small_m_inputs,
)

_TOKENS = [1, 2]
_WEIGHT_KEYS = ["w1", "w1_scale", "w2", "w2_scale"]
_ROUTE_KEYS = ["x", "topk_weights", "topk_ids"]
_SEEDS = itertools.count()


def _weights() -> tuple:
    """The weights of all experts: one set, which every call reads by expert id."""
    return generate_moe_mxfp4_a8w4_small_m_inputs(1)[1:5]


def _routes(tokens: int, routing: str) -> tuple:
    """Tokens and routes of one call; each pool entry takes other experts."""
    inputs = generate_moe_mxfp4_a8w4_small_m_inputs(tokens, routing, next(_SEEDS))
    return inputs[0], inputs[5], inputs[6]


def run_benchmark(args) -> None:
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )
    benchmark = triton.testing.Benchmark(
        x_names=["T"],
        x_vals=[args.tokens] if args.tokens else _TOKENS,
        line_arg="provider",
        line_vals=["gluon"],
        line_names=["moe_mxfp4_a8w4_small_m"],
        styles=[("green", "-")],
        ylabel="Time (ms)",
        plot_name=get_caller_name_no_ext(),
        args={},
    )

    @triton.testing.perf_report([benchmark])
    def bench(T: int, provider: str) -> float:
        bencher.build_pool(
            [functools.partial(_routes, T, args.routing)],
            [_ROUTE_KEYS],
            inp_gen_fixed_fns=[_weights],
            inp_fixed_keys=[_WEIGHT_KEYS],
        )
        fn = functools.partial(moe_mxfp4_a8w4_small_m, swiglu_limit=args.swiglu_limit)
        return bencher.bench(fn)

    bench.run(print_data=True, show_plots=False)


def main(args=None) -> None:
    parser = get_parser("MoE MXFP4 a8w4 small M")
    parser.add_argument(
        "--tokens", type=int, default=None, help="One token count (default: 1 and 2)."
    )
    parser.add_argument(
        "--routing",
        choices=["uniform", "skewed"],
        default="uniform",
        help="Distinct random experts per token, or the same six for every token.",
    )
    parser.add_argument(
        "--swiglu-limit", type=float, default=10.0, help="Clamp of gate and up."
    )
    run_benchmark(parser.parse_args(args))


if __name__ == "__main__":
    main()
