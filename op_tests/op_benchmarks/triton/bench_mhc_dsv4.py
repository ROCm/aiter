# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Benchmark for DSV4 MHC kernels: mhc_pre_dsv4, mhc_post_dsv4, mhc_head_dsv4.

Usage:
    python bench_mhc_dsv4.py
    python bench_mhc_dsv4.py --op head
    python bench_mhc_dsv4.py --op post
    python bench_mhc_dsv4.py --op pre_carried --backward
    python bench_mhc_dsv4.py --metric bandwidth
"""

import functools

import torch
import triton

from aiter.ops.triton.fusions.mhc import mhc_head_dsv4, mhc_post_dsv4, mhc_pre_dsv4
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

# DSV4 representative shapes: (M, n, C)
_SHAPES = [
    (64, 4, 1024),
    (256, 4, 1024),
    (1024, 4, 1024),
    (4096, 4, 1024),
    (16384, 4, 1024),
    (64, 4, 512),
    (1024, 4, 512),
    (9236, 4, 5120),
]


def _make_pre_inputs(M, n, C, dtype, device="cuda"):
    rows = 2 * n + n * n
    residual = torch.randn(M, n, C, dtype=dtype, device=device) * 0.1
    fn = torch.randn(rows, n * C, dtype=torch.float32, device=device) * 0.02
    scale = torch.ones(3, dtype=torch.float32, device=device)
    base = torch.zeros(rows, dtype=torch.float32, device=device)
    return residual, fn, scale, base


def _make_pre_carried_inputs(M, n, C, dtype, device="cuda"):
    pre_mix = torch.rand((M, n), dtype=torch.float32, device=device)
    return (*_make_pre_inputs(M, n, C, dtype, device), pre_mix)


def _make_head_inputs(M, n, C, dtype, device="cuda"):
    residual = torch.randn(M, n, C, dtype=dtype, device=device) * 0.1
    fn = torch.randn(n, n * C, dtype=torch.float32, device=device) * 0.02
    scale = torch.ones(1, dtype=torch.float32, device=device)
    base = torch.zeros(n, dtype=torch.float32, device=device)
    return residual, fn, scale, base


def _make_post_inputs(M, n, C, dtype, device="cuda"):
    residual = torch.randn(M, n, C, dtype=dtype, device=device) * 0.1
    post_mix = torch.randn(M, n, 1, dtype=torch.float32, device=device)
    comb_mix = torch.randn(M, n, n, dtype=torch.float32, device=device)
    layer_input = torch.randn(M, C, dtype=dtype, device=device)
    return layer_input, residual, post_mix, comb_mix


def _with_backward(kernel_fn):
    """Forward, then the gradients of all the inputs with the outputs as cotangents."""

    def run(**inputs):
        inputs = {k: t.detach().requires_grad_() for k, t in inputs.items()}
        outputs = kernel_fn(**inputs)
        outputs = outputs if isinstance(outputs, tuple) else (outputs,)
        cotangents = [t.detach() for t in outputs]
        return torch.autograd.grad(outputs, list(inputs.values()), cotangents)

    return run


def benchmark(args):
    op = args.op
    unit = "ms" if args.metric == "time" else "GB/s"
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )

    x_vals = [(M, n, C) for M, n, C in _SHAPES]

    config = triton.testing.Benchmark(
        x_names=["M", "n", "C"],
        x_vals=x_vals,
        line_arg="provider",
        line_vals=[op],
        line_names=[f"{op} ({unit})"],
        styles=[("blue", "-")],
        ylabel=unit,
        plot_name=get_caller_name_no_ext(),
        args={},
    )

    @triton.testing.perf_report([config])
    def _run(M, n, C, provider):
        hp = dtype.itemsize
        if op in ("pre", "pre_carried"):
            carried = op == "pre_carried"
            make_inputs = _make_pre_carried_inputs if carried else _make_pre_inputs
            _p_gen = functools.partial(make_inputs, M, n, C, dtype)
            _out_val_keys = ["residual", "fn", "scale", "base"]
            _out_val_keys += ["pre_mix"] if carried else []
            kernel_fn = mhc_pre_dsv4
            rows = 2 * n + n * n
            # reads: residual + fn + scale + base; writes: post_mix + comb_mix + layer_input
            mem = (
                M * n * C * hp
                + rows * n * C * 4
                + 3 * 4
                + rows * 4
                + M * n * 4  # post_mix fp32
                + M * n * n * 4  # comb_mix fp32
                + M * C * hp  # layer_input
                + (2 * M * n * 4 if carried else 0)  # pre_mix in and out
            )
        elif op == "post":
            _p_gen = functools.partial(_make_post_inputs, M, n, C, dtype)
            _out_val_keys = ["layer_input", "residual", "post_mix", "comb_mix"]
            kernel_fn = mhc_post_dsv4
            # reads: layer_input + residual + post_mix + comb_mix; writes: output
            mem = (
                M * C * hp + M * n * C * hp + M * n * 4 + M * n * n * 4 + M * n * C * hp
            )
        else:  # head
            _p_gen = functools.partial(_make_head_inputs, M, n, C, dtype)
            _out_val_keys = ["residual", "fn", "scale", "base"]
            kernel_fn = mhc_head_dsv4
            # reads: residual + fn + scale + base; writes: output
            mem = M * n * C * hp + n * n * C * 4 + 1 * 4 + n * 4 + M * C * hp

        bencher.build_pool([_p_gen], [_out_val_keys])
        ms = bencher.bench(_with_backward(kernel_fn) if args.backward else kernel_fn)
        if args.metric == "time":
            return ms
        return mem * 1e-9 / (ms * 1e-3)

    _run.run(save_path="." if args.o else None, print_data=True, show_plots=False)


def parse_args():
    parser = get_parser(kernel_name="MHC DSV4 kernels")
    parser.add_argument(
        "--op",
        choices=["pre", "pre_carried", "post", "head"],
        default="pre",
        help="Which DSV4 op to benchmark (default: pre)",
    )
    parser.add_argument(
        "--dtype",
        choices=["bf16", "fp16"],
        default="bf16",
    )
    override_parser_action(
        parser, action="--metric", choices=["time", "bandwidth"], default="time"
    )
    parser.add_argument("-o", action="store_true", default=False)
    parser.add_argument(
        "--backward",
        action="store_true",
        default=False,
        help="Time forward and backward together (--metric time only)",
    )
    args = parser.parse_args()
    if args.backward and args.metric != "time":
        parser.error("--backward needs --metric time")
    return args


def main():
    args = parse_args()
    torch.manual_seed(0)
    benchmark(args)


if __name__ == "__main__":
    main()
