# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Benchmark mla_nvfp4_prefill_update_cache: the NVFP4 MLA cache write of one
layer of a prefill step. Inputs rotate through a pool, so each call reads its
latent from HBM."""

import sys

import triton

from aiter.ops.triton.attention.mla_nvfp4_prefill_update_cache import (
    NOPE,
    ROPE,
    mla_nvfp4_prefill_update_cache,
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
from op_tests.triton_tests.attention.test_mla_nvfp4_prefill_update_cache import (
    generate_inputs,
)

KEYS = [
    "k_nope",
    "k_rope",
    "gather",
    "page_ids",
    "tile_ids",
    "valid_tokens",
    "kv_nope",
    "kv_aux",
]


def bench_fn(bencher, tokens, req_len, metric):
    lengths = [req_len] * (tokens // req_len) + (
        [tokens % req_len] if tokens % req_len else []
    )

    def gen():
        inputs = generate_inputs(lengths)
        return tuple(inputs[k] for k in KEYS)

    rot_bufs = bencher.build_pool([gen], [KEYS])
    ms = bencher.bench(mla_nvfp4_prefill_update_cache)
    tiles = rot_bufs[0]["page_ids"].numel()
    # Reads of the latent, writes of 4096 NoPE and 2048 AUX bytes per tile.
    mem = tokens * (NOPE + ROPE) * 2 + tiles * (4096 + 2048)
    if metric == "time":
        return ms
    if metric == "bandwidth":
        return mem / (ms * 1e-3) * 1e-9
    raise ValueError("Unknown metric: " + metric)


def run_benchmark(args):
    tokens = [args.M] if args.M else [16, 256, 1024, 4096, 8192, 16384, 32768]
    benchmark = triton.testing.Benchmark(
        x_names=["tokens"],
        x_vals=tokens,
        line_arg="provider",
        line_vals=["triton"],
        line_names=["mla_nvfp4_prefill_update_cache"],
        ylabel={"time": "Time (ms)", "bandwidth": "GB/s"}[args.metric],
        plot_name=get_caller_name_no_ext(),
        args={"req_len": args.req_len, "metric": args.metric},
    )
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )

    @triton.testing.perf_report([benchmark])
    def bench(tokens, req_len, metric, provider):
        return bench_fn(bencher, tokens, req_len, metric)

    bench.run(save_path="." if args.o else None, print_data=True)


def parse_args(argv=None):
    parser = get_parser("mla_nvfp4_prefill_update_cache")
    parser.add_argument(
        "-M", type=int, default=None, help="Tokens of the step (default: a sweep)."
    )
    parser.add_argument(
        "--req-len", type=int, default=1024, help="Tokens of each request."
    )
    parser.add_argument("-o", action="store_true", help="Write results to a CSV file.")
    # The op does no arithmetic worth a FLOP count.
    parser.set_defaults(metric="bandwidth")
    args = parser.parse_args(argv)
    if args.metric == "throughput":
        parser.error("--metric throughput is not supported; use time or bandwidth")
    return args


def main(argv=None):
    run_benchmark(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
