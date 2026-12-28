#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Grouped column-wise MXFP4 quantization against per-expert transpose + quant.

Device time only. The grouped op also replaces one launch per expert with a
single launch, so its host-side saving does not appear in these graph-replay
numbers.
"""

import functools
import itertools
import sys

import torch
import triton

from aiter.ops.triton.quant.grouped_mxfp4_colwise import (
    quantize_grouped_mxfp4_colwise,
)
from aiter.ops.triton.quant.quant import dynamic_mxfp4_quant
from aiter.ops.triton.utils.mxfp4_wgrad import build_mxfp4_wgrad_metadata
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
from op_tests.triton_tests.quant.test_grouped_mxfp4_colwise import (
    PAD_MULTIPLE,
    generate_grouped_mxfp4_colwise_inputs,
)

# Qwen3-30B-A3B EP4 expert row counts, plus a small shape for launch overhead.
_QWEN3_EP4_COUNTS = (1536, 1280, 1152, 1024, 960, 896, 768, 640) * 4
_SMALL_COUNTS = (128, 256, 0, 33)
_DEFAULT_SHAPES = [
    (_QWEN3_EP4_COUNTS, 2048),
    (_QWEN3_EP4_COUNTS, 768),
    (_SMALL_COUNTS, 2048),
]


def _bench_fn(bencher, counts, features, metric, provider):
    generator = functools.partial(
        generate_grouped_mxfp4_colwise_inputs, counts, features
    )
    rot_bufs = bencher.build_pool([generator], [["x"]])
    device = rot_bufs[0]["x"].device
    metadata = build_mxfp4_wgrad_metadata(counts, device, PAD_MULTIPLE)
    offsets = list(itertools.accumulate(counts, initial=0))

    if provider == "grouped":

        def call(x):
            return quantize_grouped_mxfp4_colwise(x, metadata)

    else:
        # The baseline has to produce the same padded pack, so each expert's
        # transpose goes into a zero-filled buffer of its padded length first.
        # Quantizing the unpadded transpose would compare against a smaller
        # output than the grouped kernel writes.
        pad = metadata.pad_multiple
        spans = [
            (start, end, ((end - start + pad - 1) // pad) * pad)
            for start, end in itertools.pairwise(offsets)
            if end > start
        ]

        def call(x):
            out = []
            for start, end, length in spans:
                padded = torch.zeros(
                    (x.shape[1], length), dtype=x.dtype, device=x.device
                )
                padded[:, : end - start] = x[start:end].T
                out.append(dynamic_mxfp4_quant(padded))
            return out

    ms = bencher.bench(call)

    x = rot_bufs[0]["x"]
    # Reads are of the real rows; writes are of the padded rows, because the
    # pack is padded up to the consumer's K tile.
    read = x.numel() * x.element_size()
    padded_elements = metadata.padded_rows * x.shape[1]
    written = padded_elements * (0.5 + 1 / 32)
    # The per-expert path additionally writes the padded BF16 transpose and
    # reads it back, which is the traffic the grouped kernel removes.
    transpose = (
        2 * padded_elements * x.element_size() if provider == "per_expert" else 0
    )
    traffic = read + written + transpose

    if metric == "time":
        return ms
    if metric == "bandwidth":
        return traffic / (ms * 1e-3) * 1e-9
    raise ValueError(
        f"{metric} is not defined for a quantization op; "
        "use --metric time or bandwidth"
    )


def run_benchmark(args):
    if args.colwise_shape:
        count, features = args.colwise_shape
        shapes = [((count,) * 32, features)]
    else:
        shapes = _DEFAULT_SHAPES
    # The x axis has to stay numeric for the plot, so it carries the total row
    # count and the per-expert distribution is looked back up here.
    counts_by_rows = {sum(counts): counts for counts, _ in shapes}
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )
    unit = "Time_(ms)" if args.metric == "time" else "Bandwidth_(GB/s)"
    benchmark = triton.testing.Benchmark(
        x_names=["rows", "features"],
        x_vals=[[sum(counts), features] for counts, features in shapes],
        line_arg="provider",
        line_vals=["per_expert", "grouped"],
        line_names=["per-expert transpose + quant", "grouped colwise"],
        ylabel=unit,
        plot_name=get_caller_name_no_ext(),
        args={"metric": args.metric},
    )

    @triton.testing.perf_report([benchmark])
    def bench(rows, features, metric, provider, **kwargs):
        return _bench_fn(bencher, counts_by_rows[rows], features, metric, provider)

    bench.run(save_path="." if args.o else None, print_data=True)


def parse_args(args: list[str] | None = None):
    parser = get_parser("Grouped column-wise MXFP4 quantization")
    # Quantization is memory-bound, so the default is bandwidth, not throughput.
    override_parser_action(parser, action="--metric", default="bandwidth")
    parser.add_argument(
        "-o", action="store_true", default=False, help="Write the plot to the CWD."
    )
    parser.add_argument(
        "--colwise-shape",
        type=int,
        nargs=2,
        metavar=("ROWS_PER_EXPERT", "FEATURES"),
        help="One uniform 32-expert shape instead of the default sweep.",
    )
    return parser.parse_known_args(args)[0]


def main(args: list[str] | None = None):
    if not torch.cuda.is_available():
        print("CUDA is required")
        sys.exit()
    run_benchmark(parse_args(args))


if __name__ == "__main__":
    main()
