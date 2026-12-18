# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""
Benchmark for the fused norm + table-indexed modulation (AdaLN) kernels:
RMSNorm or LayerNorm, forward or backward.
"""

import functools
import sys

import torch
import triton

from aiter.ops.triton.fusions.fused_rmsnorm_indexed_adaln import (
    fused_layernorm_indexed_adaln,
    fused_layernorm_indexed_adaln_backward,
    fused_rmsnorm_indexed_adaln,
    fused_rmsnorm_indexed_adaln_backward,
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
from op_tests.triton_tests.fusions.test_fused_rmsnorm_indexed_adaln import make

_PROVIDERS = ("rmsnorm_fwd", "layernorm_fwd", "rmsnorm_bwd", "layernorm_bwd")
# [M, N] arrays moved: the forward reads x and writes out; the backward reads
# x and dy and writes dx.
_ARRAYS = {"fwd": 2, "bwd": 3}
# Wan2.2-5B: hidden 3072.
_HIDDEN = 3072
_TOKENS = (64, 256, 1024, 4096, 16384)

_FWD_KEYS = ["x", "weight", "shift", "scale", "indices"]
_BWD_KEYS = ["grad_out", "x", "weight", "scale", "indices"]


def _generate_fwd_inputs(M, N, G, scattered):
    x, weight, shift, scale, indices = make(
        M, N, G, torch.bfloat16, "cuda", runs=not scattered
    )
    return x, weight, shift, scale, indices


def _generate_bwd_inputs(M, N, G, scattered):
    x, weight, _, scale, indices = make(
        M, N, G, torch.bfloat16, "cuda", runs=not scattered
    )
    grad_out = torch.randn((M, N), dtype=torch.bfloat16, device="cuda")
    return grad_out, x, weight, scale, indices


def _rmsnorm_fwd(x, weight, shift, scale, indices, **_):
    return fused_rmsnorm_indexed_adaln(x, weight, shift, scale, indices, eps=1e-6)


def _layernorm_fwd(x, weight, shift, scale, indices, **_):
    return fused_layernorm_indexed_adaln(x, shift, scale, indices, eps=1e-6)


def _rmsnorm_bwd(grad_out, x, weight, scale, indices, **_):
    return fused_rmsnorm_indexed_adaln_backward(
        grad_out, x, weight, scale, indices, eps=1e-6
    )


def _layernorm_bwd(grad_out, x, weight, scale, indices, **_):
    return fused_layernorm_indexed_adaln_backward(grad_out, x, scale, indices, eps=1e-6)


_FNS = {
    "rmsnorm_fwd": _rmsnorm_fwd,
    "layernorm_fwd": _layernorm_fwd,
    "rmsnorm_bwd": _rmsnorm_bwd,
    "layernorm_bwd": _layernorm_bwd,
}


def bench_fn_impl(bencher, M, N, provider, metric, args):
    direction = provider.rsplit("_", 1)[1]
    gen = _generate_fwd_inputs if direction == "fwd" else _generate_bwd_inputs
    keys = _FWD_KEYS if direction == "fwd" else _BWD_KEYS
    _p_gen = functools.partial(gen, M, N, args.G, args.scattered)
    rot_bufs = bencher.build_pool([_p_gen], [keys])
    mem = _ARRAYS[direction] * M * N * rot_bufs[0]["x"].element_size()

    ms = bencher.bench(_FNS[provider])
    if metric == "time":
        return ms * 1000  # us
    if metric == "bandwidth":
        return mem / (ms * 1e-3) * 1e-9  # GB/s
    raise ValueError(f"unknown metric {metric}")


def run_benchmark(args):
    providers = _PROVIDERS if args.provider == "all" else (args.provider,)
    metrics = ("time", "bandwidth") if args.metric == "all" else (args.metric,)
    line_vals = [f"{p}_{m}" for m in metrics for p in providers]
    x_vals = [(args.M, args.N)] if args.M else [(m, args.N) for m in _TOKENS]

    benchmark = triton.testing.Benchmark(
        x_names=["M", "N"],
        x_vals=x_vals,
        line_arg="provider",
        line_vals=line_vals,
        line_names=line_vals,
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
    parser = get_parser(kernel_name="fused indexed adaln")
    parser.add_argument("-M", type=int, default=None, help="Number of tokens")
    parser.add_argument("-N", type=int, default=_HIDDEN, help="Hidden size")
    parser.add_argument("-G", type=int, default=9, help="Modulation table rows")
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
        help="Norm and direction to time",
    )
    override_parser_action(
        parser,
        action="--metric",
        choices=["all", "time", "bandwidth"],
        default="all",
        help="Metric to report (default: all)",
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
        print("Retrieving VGPR usage for fused_indexed_adaln...")
        print_vgpr(lambda: run_benchmark(args), get_caller_name_no_ext())
        return 0
    run_benchmark(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
