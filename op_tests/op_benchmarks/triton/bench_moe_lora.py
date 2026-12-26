# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import functools

import triton

from aiter.ops.triton.moe.moe_lora import moe_lora_expand, moe_lora_shrink
from op_tests.op_benchmarks.triton.utils.argparse import (
    get_do_bench_graph_kwargs,
    get_parser,
    get_rot_bufs_kwargs,
)
from op_tests.op_benchmarks.triton.utils.benchmark_utils import get_caller_name_no_ext
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)
from op_tests.triton_tests.moe.test_moe_lora import (
    expand_torch,
    generate_moe_lora_inputs,
    shrink_torch,
)

X_NAMES = ["op", "M", "E", "topk", "inter", "rank", "ranks"]
_ROUTES = ["sorted_token_ids", "sorted_expert_ids", "num_valid_ids"]
OPS = {
    "expand": (moe_lora_expand, expand_torch, ["t", "b", "gate_up", *_ROUTES]),
    "shrink": (
        functools.partial(moe_lora_shrink, swiglu_limit=10.0),
        functools.partial(shrink_torch, swiglu_limit=10.0),
        ["gate_up", "a", "u", *_ROUTES, "sorted_weights"],
    ),
}


def get_x_vals(M=None):
    """DeepSeek-V4.1-Flash on one of 8 expert-parallel ranks, with rank-16 adapters."""
    m_vals = [8, 64, 512, 4096] if M is None else [M]
    return [(op, m, 384, 6, 2304, 16, 8) for op in OPS for m in m_vals]


def trim_routes(entry, block_m):
    """Drop the unused blocks. The torch path has no early exit, so this gives it only
    the blocks with routes."""
    blocks = triton.cdiv(int(entry["num_valid_ids"][0]), block_m)
    entry["sorted_expert_ids"] = entry["sorted_expert_ids"][:blocks]
    for name in ("sorted_token_ids", "sorted_weights"):
        if name in entry:
            entry[name] = entry[name][: blocks * block_m]


def bench_fn(bencher, op, M, E, topk, inter, rank, ranks, provider):
    """Time in us of one call."""
    op_fn, torch_fn, names = OPS[op]

    def generate():
        inputs = generate_moe_lora_inputs(M, E, topk, inter, rank, ranks)
        return tuple(inputs[name] for name in (*names, "block_m"))

    pool = bencher.build_pool([generate], [[*names, "block_m"]])
    if provider == "torch":
        for entry in pool:
            trim_routes(entry, entry["block_m"])
    return bencher.bench(op_fn if provider == "triton" else torch_fn) * 1e3


def main():
    parser = get_parser("MoE LoRA expand and shrink")
    parser.add_argument("-M", type=int, help="time only this number of tokens")
    parser.add_argument(
        "--compare", action="store_true", help="also time the torch path"
    )
    parser.add_argument("-o", action="store_true", help="write a CSV file")
    args = parser.parse_args()

    providers = ["triton", "torch"] if args.compare else ["triton"]
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )
    benchmark = triton.testing.Benchmark(
        x_names=X_NAMES,
        x_vals=get_x_vals(args.M),
        line_arg="provider",
        line_vals=providers,
        line_names=providers,
        styles=[("green", "-"), ("blue", "-")][: len(providers)],
        ylabel="us",
        plot_name=get_caller_name_no_ext(),
        args={},
    )
    run = triton.testing.perf_report([benchmark])(functools.partial(bench_fn, bencher))
    run.run(save_path="." if args.o else None, print_data=True)


if __name__ == "__main__":
    main()
