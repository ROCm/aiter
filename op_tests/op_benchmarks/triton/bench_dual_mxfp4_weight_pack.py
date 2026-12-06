#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Benchmark the one-read dual MXFP4 weight pack against two independent calls."""

import functools
import sys

import torch
import triton

from aiter.ops.triton.quant.dual_mxfp4_weight_pack import quantize_mxfp4_weight_dual
from aiter.ops.triton.quant.quant import dynamic_mxfp4_quant
from aiter.ops.triton.utils._triton import arch_info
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
from op_tests.triton_tests.quant.test_dual_mxfp4_weight_pack import (
    generate_dual_mxfp4_weight_pack_inputs,
)

# Qwen3-30B-A3B EP4 expert weights: w1 is [E, H, 2I] and w2 is [E, I, H].
_DEFAULT_SHAPES = [(32, 2048, 1536), (32, 768, 2048), (2, 128, 128)]


def _two_calls(weight):
    """What a caller without this op must do: quantize each orientation separately."""
    rows = weight.reshape(-1, weight.shape[-1])
    transposed = weight.transpose(1, 2).contiguous()
    return (
        dynamic_mxfp4_quant(rows),
        dynamic_mxfp4_quant(transposed.reshape(-1, transposed.shape[-1])),
    )


def _bench_fn(bencher, e, m, n, metric, provider):
    generator = functools.partial(generate_dual_mxfp4_weight_pack_inputs, e, m, n)
    rot_bufs = bencher.build_pool([generator], [["weight"]])

    fn = quantize_mxfp4_weight_dual if provider == "dual" else _two_calls
    ms = bencher.bench(fn)

    weight = rot_bufs[0]["weight"]
    read_bytes = weight.numel() * weight.element_size()
    # Both orientations write an FP4 payload (half a byte per element) and an
    # E8M0 scale per 32 elements. The dual pack reads the BF16 weight once; the
    # two-call path reads it twice and also materializes a BF16 transpose.
    write_bytes = 2 * (weight.numel() // 2 + weight.numel() // 32)
    if provider == "dual":
        mem = read_bytes + write_bytes
    else:
        mem = 3 * read_bytes + write_bytes

    if metric == "time":
        return ms
    if metric == "bandwidth":
        return mem / (ms * 1e-3) * 1e-9
    raise ValueError(
        f"{metric} is not defined for a quantizer; use --metric time or bandwidth"
    )


def run_benchmark(args):
    shapes = [tuple(args.weight_shape)] if args.weight_shape else _DEFAULT_SHAPES
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )
    unit = "Time_(ms)" if args.metric == "time" else "Bandwidth_(GB/s)"
    benchmark = triton.testing.Benchmark(
        x_names=["E", "M", "N"],
        x_vals=[list(shape) for shape in shapes],
        line_arg="provider",
        line_vals=["two_calls", "dual"],
        line_names=["two independent calls", "one-read dual pack"],
        ylabel=unit,
        plot_name=get_caller_name_no_ext(),
        args={"metric": args.metric},
    )

    @triton.testing.perf_report([benchmark])
    def bench(E, M, N, metric, provider, **kwargs):
        return _bench_fn(bencher, E, M, N, metric, provider)

    bench.run(save_path="." if args.o else None, print_data=True)


def parse_args(args: list[str] | None = None):
    parser = get_parser("One-read dual-orientation MXFP4 weight pack")
    # A quantizer has no useful FLOP count, so the default metric is bandwidth.
    override_parser_action(parser, action="--metric", default="bandwidth")
    parser.add_argument(
        "-o", action="store_true", default=False, help="Write the plot to the CWD."
    )
    parser.add_argument(
        "--weight-shape",
        type=int,
        nargs=3,
        metavar=("E", "M", "N"),
        help="One [E, M, N] expert weight shape instead of the default sweep.",
    )
    return parser.parse_known_args(args)[0]


def main(args: list[str] | None = None):
    if not arch_info.is_fp4_avail():
        print("MXFP4 is not available on this architecture")
        sys.exit()
    if arch_info.get_arch() != "gfx950":
        print("The dual MXFP4 weight pack supports gfx950 only")
        sys.exit()
    run_benchmark(parse_args(args))


if __name__ == "__main__":
    main()
