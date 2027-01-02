# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Benchmark ``gated_delta_product_prefill`` and the gated delta rule operators.

A gated delta rule has one update for each token. These operators get each update of a
token as one more token, with the query at the last of them. The times do not include
that expansion of the inputs.

Examples::

    python bench_gated_delta_product.py
    python bench_gated_delta_product.py --seq-lens 1020 1020 --prefix-lens 0 4096
"""

import argparse
from functools import partial

import torch

from aiter import logger
from aiter.ops.triton.gated_delta_net import (
    build_gated_delta_product_prefill_plan,
    chunk_gated_delta_rule,
    chunk_gated_delta_rule_opt_vk,
    gated_delta_product_prefill,
)
from op_tests.op_benchmarks.triton.utils.argparse import (
    get_do_bench_graph_kwargs,
    get_parser,
    get_rot_bufs_kwargs,
)
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)
from op_tests.triton_tests.gated_delta_net.test_gated_delta_product import (
    K_DIM,
    V_DIM,
    make_inputs,
)

# Name: (new tokens of each prompt, tokens that are already in its state).
DEFAULT_CASES = {
    "one prompt of 16384": ([16384], [0]),
    "a later chunk of 16384": ([16384], [32768]),
    "a last chunk of 13187": ([13187], [32768]),
    "8 prompts of 2048": ([2048] * 8, [0] * 8),
    "one prompt of 1024": ([1024], [0]),
}
INPUT_KEYS = ["q", "k", "v", "g", "beta", "states"]
RULE_OPTIONS = {"output_final_state": True, "use_qk_l2norm_in_kernel": True}


def _product_inputs(seq_lens, num_updates, num_heads):
    x = make_inputs(sum(seq_lens), num_updates, num_heads, len(seq_lens))
    return tuple(x[key] for key in INPUT_KEYS)


def _rule_inputs(seq_lens, num_updates, num_heads):
    """Each update as one token of a gated delta rule, with batch size 1."""
    q, k, v, g, beta, states = _product_inputs(seq_lens, num_updates, num_heads)
    q_all, g_all = torch.zeros_like(k), torch.zeros_like(beta)
    q_all[:, -1], g_all[:, 0] = q, g
    rows = (x.flatten(0, 1)[None] for x in (q_all, k, v, g_all, beta))
    return (*rows, states)


def _product(seq_lens, prefix_lens, num_updates):
    return partial(
        gated_delta_product_prefill,
        state_indices=torch.arange(len(seq_lens), dtype=torch.int32, device="cuda"),
        plan=build_gated_delta_product_prefill_plan(
            seq_lens, num_updates, "cuda", prefix_lens
        ),
    )


def _batched(seq_lens, x):
    # One batch row for each prompt: the metadata of a packed batch is not possible in a
    # CUDA graph.
    return {name: t.view(len(seq_lens), -1, *t.shape[2:]) for name, t in x.items()}


def _rule(seq_lens, prefix_lens, num_updates):
    def run(states, **x):
        return chunk_gated_delta_rule(
            **_batched(seq_lens, x),
            initial_state=states.view(len(seq_lens), -1, K_DIM, V_DIM),
            **RULE_OPTIONS,
        )

    return run


def _rule_opt_vk(seq_lens, prefix_lens, num_updates):
    indices = torch.arange(len(seq_lens), dtype=torch.int32, device="cuda")

    def run(states, **x):
        return chunk_gated_delta_rule_opt_vk(
            **_batched(seq_lens, x),
            initial_state=states,
            initial_state_indices=indices,
            **RULE_OPTIONS,
        )

    return run


OPS = {
    "gated_delta_product_prefill": (_product_inputs, _product),
    "chunk_gated_delta_rule_opt_vk": (_rule_inputs, _rule_opt_vk),
    "chunk_gated_delta_rule": (_rule_inputs, _rule),
}


def _work(seq_lens, num_updates, num_heads):
    """FLOPs of the recurrence, and bytes of its inputs, outputs and states."""
    rows = sum(seq_lens) * num_heads
    flops = rows * (4 * num_updates + 2) * K_DIM * V_DIM
    data = rows * (1 + num_updates) * (2 * (K_DIM + V_DIM) + 4)
    return flops, data + len(seq_lens) * num_heads * K_DIM * V_DIM * 4 * 2


def run(args: argparse.Namespace) -> None:
    cases = DEFAULT_CASES
    if args.seq_lens:
        prefix_lens = args.prefix_lens or [0] * len(args.seq_lens)
        cases = {"custom": (args.seq_lens, prefix_lens)}
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )
    logger.info(
        "%-24s %-30s %9s %9s %7s", "case", "operator", "time (us)", "TFLOP/s", "TB/s"
    )
    for name, (seq_lens, prefix_lens) in cases.items():
        flops, data = _work(seq_lens, args.num_updates, args.num_heads)
        for op in args.op:
            make, build = OPS[op]
            if build is not _product and len(set(seq_lens)) > 1:
                logger.info("%-24s %-30s needs equal lengths", name, op)
                continue
            fn = build(seq_lens, prefix_lens, args.num_updates)
            gen = partial(make, seq_lens, args.num_updates, args.num_heads)
            bencher.build_pool([gen], [INPUT_KEYS])
            us = bencher.bench(fn) * 1e3
            logger.info(
                "%-24s %-30s %9.1f %9.1f %7.3f",
                name,
                op,
                us,
                flops / us * 1e-6,
                data / us * 1e-6,
            )


def parse_args() -> argparse.Namespace:
    parser = get_parser("gated_delta_product_prefill")
    parser.set_defaults(graph_kernels_per_graph=50)
    parser.add_argument("--seq-lens", type=int, nargs="+", help="new tokens")
    parser.add_argument("--prefix-lens", type=int, nargs="+", help="earlier tokens")
    parser.add_argument("--num-updates", type=int, default=3, help="for each token")
    parser.add_argument("--num-heads", type=int, default=20)
    parser.add_argument("--op", nargs="+", choices=OPS, default=list(OPS))
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
