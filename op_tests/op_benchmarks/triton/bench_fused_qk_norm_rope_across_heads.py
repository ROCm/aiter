# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Benchmark the fused QK norm and RoPE op on Wan attention shapes."""

import functools
import sys

import torch
import triton

from aiter import logger
from aiter.ops.triton.fusions.fused_qk_norm_rope_across_heads import (
    fused_qk_norm_rope_across_heads,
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
from op_tests.triton_tests.fusions.test_fused_qk_norm_rope_across_heads import (
    generate_qk_norm_rope_inputs,
)

arg_to_torch_dtype = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
}

_EPS = 1e-6
# (S_q, S_k, heads, rope): Wan attn1 (self, norm + RoPE) and attn2 (cross, norm
# only, 512 text tokens) of Wan2.1-1.3B (480p), Wan2.2-TI2V-5B and Wan2.1-14B (480p).
_WAN_SHAPES = [
    (32760, 32760, 12, 1),
    (32760, 512, 12, 0),
    (27280, 27280, 24, 1),
    (27280, 512, 24, 0),
    (32760, 32760, 40, 1),
    (32760, 512, 40, 0),
]


def get_benchmark_shapes(args):
    """Return [(S_q, S_k, heads, rope), ...] for the current CLI args."""
    if args.S_q:
        S_k = args.S_q if args.S_k is None else args.S_k
        return [(args.S_q, S_k, args.heads, int(not args.no_rope))]
    return _WAN_SHAPES


def bench_fn_impl(S_q, S_k, heads, rope, metric, args, bencher):
    dtype = arg_to_torch_dtype[args.dtype]
    hd = args.head_dim
    _p_gen = functools.partial(
        generate_qk_norm_rope_inputs,
        1,
        S_q,
        S_k,
        heads,
        hd,
        dtype,
        bool(rope),
        False,
        interleaved=True,
    )
    rot_bufs = bencher.build_pool([_p_gen], [["q", "k", "wq", "wk", "cos", "sin"]])
    q = rot_bufs[0]["q"]
    N = heads * hd
    # q and k are read once and written once.
    mem = 2 * (S_q + S_k) * N * q.element_size()

    def _run(q, k, wq, wk, cos, sin):
        fused_qk_norm_rope_across_heads(q, k, wq, wk, _EPS, hd, cos, sin)

    ms = bencher.bench(_run)
    if metric == "time":
        return ms * 1000  # us
    if metric == "bandwidth":
        return mem / (ms * 1e-3) * 1e-9  # GB/s
    raise ValueError(f"unknown metric {metric}")


def run_benchmark(args):
    metrics = ("time", "bandwidth") if args.metric == "all" else (args.metric,)
    line_vals = [f"triton_{m}" for m in metrics]

    benchmark = triton.testing.Benchmark(
        x_names=["S_q", "S_k", "heads", "rope"],
        x_vals=get_benchmark_shapes(args),
        line_arg="provider",
        line_vals=line_vals,
        line_names=line_vals,
        styles=[("red", "-"), ("blue", "-")][: len(line_vals)],
        ylabel="",
        plot_name=get_caller_name_no_ext() + f"_{args.dtype}",
        args={},
    )
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )

    @triton.testing.perf_report([benchmark])
    def bench_fn(S_q, S_k, heads, rope, provider):
        metric = provider.removeprefix("triton_")
        return bench_fn_impl(S_q, S_k, heads, rope, metric, args, bencher)

    bench_fn.run(save_path="." if args.o else None, print_data=True)


def parse_args():
    parser = get_parser(kernel_name="fused QK norm across heads + RoPE")
    parser.add_argument("--S_q", type=int, default=None, help="Query tokens")
    parser.add_argument("--S_k", type=int, default=None, help="Key tokens")
    parser.add_argument("--heads", type=int, default=12, help="Attention heads")
    parser.add_argument("--head_dim", type=int, default=128, help="Head dim")
    parser.add_argument("--no_rope", action="store_true", help="Norm only")
    parser.add_argument(
        "--dtype", type=str, default="bf16", choices=list(arg_to_torch_dtype)
    )
    override_parser_action(
        parser, action="--metric", choices=["all", "time", "bandwidth"], default="all"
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
    return parser.parse_args()


def main():
    args = parse_args()
    if args.print_vgpr:
        logger.info(
            "Retrieving VGPR usage for fused_qk_norm_rope_across_heads kernels..."
        )
        print_vgpr(lambda: run_benchmark(args), get_caller_name_no_ext())
        return 0
    run_benchmark(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
