# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Benchmark the fused DSA indexer prepare op (two Gluon launches).

Timed under CUDA graph replay over a rotating input pool, so weights and
activations are not cache resident between calls.

Usage:
    python3 bench_dsa_indexer_prepare.py
    python3 bench_dsa_indexer_prepare.py --tokens 1,2,4,8,16,32 --key-only
"""

import functools
import sys

import torch

from aiter.ops.triton.attention.dsa_indexer_prepare import (
    dsa_indexer_prepare_supported,
)
from aiter.ops.triton.utils._triton.arch_info import get_arch
from op_tests.op_benchmarks.triton.utils.argparse import (
    get_do_bench_graph_kwargs,
    get_parser,
    get_rot_bufs_kwargs,
)
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)
from op_tests.triton_tests.attention.test_dsa_indexer_prepare import (
    HID,
    PAGE,
    QK,
    STRIDE,
    H,
    _run,
    make_inputs,
)

_ROT_KEYS = [
    "x",
    "q_lora",
    "wq_b",
    "wq_b_scale",
    "wk",
    "wk_scale",
    "weights_proj",
    "norm_weight",
    "norm_bias",
    "positions",
    "cos_cache",
    "sin_cache",
    "slot_mapping",
]
_FIXED_KEYS = ["kv_cache"]


def rot_inputs(tokens, pages):
    """The per-call operands, from the unit test's make_inputs."""
    inp = make_inputs(tokens, 0, pages=pages)
    return tuple(inp[k] for k in _ROT_KEYS)


def make_cache(pages, device="cuda"):
    return (torch.zeros((pages, PAGE, STRIDE), dtype=torch.uint8, device=device),)


def fused(key_only, **kw):
    return _run(kw, key_only)


def bench_one(bencher, tokens, pages, key_only):
    gen = functools.partial(rot_inputs, tokens, pages)
    bencher.build_pool(
        [gen], [_ROT_KEYS], [functools.partial(make_cache, pages)], [_FIXED_KEYS]
    )
    return bencher.bench(functools.partial(fused, key_only)) * 1000.0  # ms -> us


def main():
    ap = get_parser(kernel_name="DSA indexer prepare")
    ap.add_argument("--tokens", default="1,2,4,8,16,32")
    ap.add_argument(
        "--pages", type=int, default=4096, help="index-K cache pages of 64 tokens"
    )
    ap.add_argument(
        "--key-only", action="store_true", help="time the key-only (skip-logits) path"
    )
    args = ap.parse_args()

    arch = get_arch()
    if arch != "gfx950":
        print(f"dsa_indexer_prepare is gfx950-only; this is {arch}")
        return 0
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )
    print(
        f"dsa_indexer_prepare on {torch.cuda.get_device_name(0)} ({arch}), hidden={HID} q_rank={QK} "
        f"heads={H} pages={args.pages} key_only={args.key_only}"
    )
    print(f"{'tokens':>7}{'us':>9}")
    for t in [int(v) for v in args.tokens.split(",")]:
        ok, reason = dsa_indexer_prepare_supported(
            *rot_inputs(t, args.pages), make_cache(args.pages)[0], args.key_only
        )
        if not ok:
            print(f"{t:>7}  unsupported: {reason}")
            continue
        us = bench_one(bencher, t, args.pages, args.key_only)
        print(f"{t:>7}{us:>9.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
