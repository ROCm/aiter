# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""quant_fp8_per_tensor_segment_m against one dynamic_per_tensor_quant_fp8_i8, with the
fill of its scale, and one fast_transpose_2d for each segment that has rows. The time does
not include the copy of the offsets to the GPU."""

import functools

import torch
import triton

from aiter.ops.triton.quant.fast_transpose import fast_transpose_2d
from aiter.ops.triton.quant.quant import dynamic_per_tensor_quant_fp8_i8
from aiter.ops.triton.quant.quant_fp8_per_tensor_segment import (
    quant_fp8_per_tensor_segment_m,
)
from op_tests.op_benchmarks.triton.utils.argparse import (
    get_do_bench_graph_kwargs,
    get_parser,
    get_rot_bufs_kwargs,
)
from op_tests.op_benchmarks.triton.utils.benchmark_utils import get_caller_name_no_ext
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)
from op_tests.triton_tests.quant.test_quant_fp8_per_tensor_segment import make_indptrs

X_NAMES = ["M", "K", "segments", "rows"]
PROVIDERS = ["segment_m", "per_segment"]


def get_seg_rows(M, segments, rows):
    """Rows of each segment: the same for all, proportional to 1 / (s + 1), half of the
    rows in one segment, or all rows in one segment."""
    weights = {
        "even": [1.0] * segments,
        "zipf": [1 / (s + 1) for s in range(segments)],
        "half": [segments - 1.0] + [1.0] * (segments - 1),
        "one": [1.0] + [0.0] * (segments - 1),
    }[rows]
    seg_rows = [int(M * w / sum(weights)) for w in weights]
    seg_rows[0] += M - sum(seg_rows)
    return seg_rows


def per_segment(x, seg_rows):
    for part in x.split(seg_rows):
        if part.shape[0]:
            q = torch.empty_like(part, dtype=torch.float8_e4m3fn)
            scale = torch.zeros(1, dtype=torch.float32, device=x.device)
            dynamic_per_tensor_quant_fp8_i8(q, part, scale)
            fast_transpose_2d(q)


def bench_fn(bencher, M, K, segments, rows, provider):
    """Time in us of one call."""
    seg_rows = get_seg_rows(M, segments, rows)

    def generate():
        x = torch.randn((M, K), dtype=torch.bfloat16, device="cuda")
        return (x, *make_indptrs(seg_rows))

    bencher.build_pool([generate], [["x", "seg_indptr", "tile_seg_indptr"]])
    if provider == "segment_m":
        op_fn = functools.partial(quant_fp8_per_tensor_segment_m, transpose=True)
    else:

        def op_fn(x, seg_indptr, tile_seg_indptr):
            per_segment(x, seg_rows)

    return bencher.bench(op_fn) * 1e3


def main():
    parser = get_parser("FP8 per-tensor quant of row segments")
    parser.add_argument("-o", action="store_true", help="write a CSV file")
    # A call of per_segment has more than 100 launches, too many for 1000 calls in a graph.
    parser.set_defaults(graph_kernels_per_graph=100)
    args = parser.parse_args()

    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )
    benchmark = triton.testing.Benchmark(
        x_names=X_NAMES,
        x_vals=[(65536, 2048, 32, rows) for rows in ("even", "zipf", "half", "one")],
        line_arg="provider",
        line_vals=PROVIDERS,
        line_names=PROVIDERS,
        styles=[("green", "-"), ("blue", "-")],
        ylabel="us",
        plot_name=get_caller_name_no_ext(),
        args={},
    )
    run = triton.testing.perf_report([benchmark])(functools.partial(bench_fn, bencher))
    run.run(save_path="." if args.o else None, print_data=True)


if __name__ == "__main__":
    main()
