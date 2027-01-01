# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Benchmark ``gated_delta_product_decode`` and the two operators that it replaces.

These are a causal convolution and a gated delta rule. That rule has one update for each
token. Thus it gets each update of a token as one more token, with the decay at the first
of them. The times do not include that expansion of the inputs.

Examples::

    python bench_gated_delta_product_decode.py
    python bench_gated_delta_product_decode.py --num-seqs 32 --window 1 2 4 8
"""

import argparse
from functools import partial

import torch

from aiter import logger
from aiter.ops.triton.gated_delta_net import (
    causal_conv1d_update_split_qkv,
    fused_rearrange_sigmoid_gated_delta_rule,
    gated_delta_product_decode,
)
from op_tests.op_benchmarks.triton.utils.argparse import (
    get_do_bench_graph_kwargs,
    get_parser,
    get_rot_bufs_kwargs,
)
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)
from op_tests.triton_tests.gated_delta_net.test_gated_delta_product_decode import (
    K_DIM,
    V_DIM,
    make_inputs,
    split,
)

PRODUCT_KEYS = [
    "qkv",
    "decay_logits",
    "update_logits",
    "a_log",
    "dt_bias",
    "conv_states",
    "conv_weight",
    "states",
    "state_indices",
    "cu_seqlens",
    "num_accepted_tokens",
]
RULE_KEYS = [*PRODUCT_KEYS, "steps", "step_a", "step_b", "step_indices"]


def _product_inputs(num_seqs, window, num_updates, num_heads):
    x = make_inputs(num_seqs, window, num_updates, num_heads)
    return tuple(x[key] for key in PRODUCT_KEYS)


def _rule_inputs(num_seqs, window, num_updates, num_heads):
    """Each update as one token of a gated delta rule."""
    x = make_inputs(num_seqs, window, num_updates, num_heads)
    q, k, v = split(x["qkv"], "qkv", num_heads)
    rows = (y.flatten(2).flatten(0, 1) for y in (q[:, None].expand_as(k), k, v))
    # Contiguous inputs, because the rule copies other inputs in each call.
    b = x["update_logits"].unflatten(1, (num_heads, num_updates)).mT.contiguous()
    a = torch.full_like(b, -float("inf"))
    a[:, 0] = x["decay_logits"]
    x["cu_seqlens"] *= num_updates
    x["num_accepted_tokens"] *= num_updates
    indices = x["state_indices"].repeat_interleave(num_updates, dim=1)
    steps = torch.cat(tuple(rows), dim=1)
    values = (x[key] for key in PRODUCT_KEYS)
    return (*values, steps, a.flatten(0, 1), b.flatten(0, 1), indices)


def _two_operators(num_updates, num_heads, x):
    num_seqs, window = x["state_indices"].shape
    causal_conv1d_update_split_qkv(
        x["qkv"].view(num_seqs, window, -1).mT,
        x["conv_states"][:, :, :3],
        x["conv_weight"],
        key_dim=num_heads * K_DIM * (1 + num_updates) // 2,
        value_dim=num_heads * V_DIM * num_updates,
        conv_state_indices=x["state_indices"][:, 0],
    )
    return fused_rearrange_sigmoid_gated_delta_rule(
        x["a_log"],
        x["step_a"],
        x["step_b"],
        x["dt_bias"],
        x["steps"],
        key_dim=num_heads * K_DIM,
        value_dim=num_heads * V_DIM,
        head_k_dim=K_DIM,
        head_v_dim=V_DIM,
        initial_state=x["states"],
        cu_seqlens=x["cu_seqlens"],
        ssm_state_indices=x["step_indices"],
        num_accepted_tokens=x["num_accepted_tokens"],
        use_qk_l2norm_in_kernel=True,
    )


def run(args: argparse.Namespace) -> None:
    num_updates, num_heads = args.num_updates, args.num_heads
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )
    ops = {
        "gated_delta_product_decode": (
            _product_inputs,
            PRODUCT_KEYS,
            gated_delta_product_decode,
        ),
        "two operators": (
            _rule_inputs,
            RULE_KEYS,
            lambda **x: _two_operators(num_updates, num_heads, x),
        ),
    }
    logger.info(
        "%6s %9s %-28s %9s %12s", "window", "sequences", "operator", "us", "state TB/s"
    )
    for window in args.window:
        for num_seqs in args.num_seqs:
            # One state to read for each sequence, and one to write for each token.
            size = num_heads * K_DIM * V_DIM * 4 * num_seqs * (1 + window)
            for name, (make, keys, fn) in ops.items():
                gen = partial(make, num_seqs, window, num_updates, num_heads)
                bencher.build_pool([gen], [keys])
                us = bencher.bench(fn) * 1e3
                logger.info(
                    "%6d %9d %-28s %9.1f %12.2f",
                    window,
                    num_seqs,
                    name,
                    us,
                    size / us * 1e-6,
                )


def parse_args() -> argparse.Namespace:
    parser = get_parser("gated_delta_product_decode")
    parser.set_defaults(graph_kernels_per_graph=200)
    parser.add_argument(
        "--num-seqs", type=int, nargs="+", default=[1, 4, 16, 32, 64, 128, 256]
    )
    parser.add_argument(
        "--window", type=int, nargs="+", default=[1, 4], help="tokens of a sequence"
    )
    parser.add_argument("--num-updates", type=int, default=3, help="for each token")
    parser.add_argument("--num-heads", type=int, default=20)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
