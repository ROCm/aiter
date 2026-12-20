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

from aiter.ops.shuffle import shuffle_weight
from aiter.ops.triton.attention.dsa_indexer_prepare import (
    dsa_indexer_prepare,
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

H, D, HID, QK, PAGE, STRIDE = 32, 128, 6144, 2048, 64, 132
EPS = 1e-6
WEIGHTS_SCALE = D**-0.5 * H**-0.5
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


def make_inputs(tokens, hidden, q_rank, heads, max_pos, pages, device="cuda"):
    bf16 = {"dtype": torch.bfloat16, "device": device}
    f32 = {"dtype": torch.float32, "device": device}
    fp8 = torch.float8_e4m3fn
    angles = torch.randn(max_pos, 32, **f32) * 3.0
    inp = {
        "x": torch.randn(tokens, hidden, **bf16),
        "q_lora": torch.randn(tokens, q_rank, **bf16),
        "wq_b": shuffle_weight(
            torch.randn(heads * D, q_rank, **f32).to(fp8), layout=(16, 16)
        ),
        "wq_b_scale": torch.rand(heads, q_rank // 128, **f32) * 2e-2,
        "wk": shuffle_weight(torch.randn(D, hidden, **f32).to(fp8), layout=(16, 16)),
        "wk_scale": torch.rand(1, hidden // 128, **f32) * 2e-2,
        "weights_proj": torch.randn(heads, hidden, **bf16) * hidden**-0.5,
        "norm_weight": torch.ones(D, **bf16),
        "norm_bias": torch.zeros(D, **bf16),
        "positions": torch.randint(0, max_pos, (tokens,), device=device),
        "cos_cache": angles.cos().to(torch.bfloat16),
        "sin_cache": angles.sin().to(torch.bfloat16),
        "slot_mapping": torch.randperm(pages * PAGE, device=device)[
            :tokens
        ].contiguous(),
    }
    return tuple(inp[k] for k in _ROT_KEYS)


def make_cache(pages, device="cuda"):
    return (torch.zeros((pages, PAGE, STRIDE), dtype=torch.uint8, device=device),)


def fused(key_only, **kw):
    return dsa_indexer_prepare(
        kw["x"],
        None if key_only else kw["q_lora"],
        None if key_only else kw["wq_b"],
        None if key_only else kw["wq_b_scale"],
        kw["wk"],
        kw["wk_scale"],
        None if key_only else kw["weights_proj"],
        kw["norm_weight"],
        kw["norm_bias"],
        kw["positions"],
        kw["cos_cache"],
        kw["sin_cache"],
        kw["slot_mapping"],
        kw["kv_cache"],
        epsilon=EPS,
        weights_scale=WEIGHTS_SCALE,
        key_only=key_only,
    )


def bench_one(bencher, tokens, pages, max_pos, key_only):
    gen = functools.partial(make_inputs, tokens, HID, QK, H, max_pos, pages)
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
    ap.add_argument("--max-pos", type=int, default=8192)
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
        probe = make_inputs(t, HID, QK, H, args.max_pos, args.pages)
        ok, reason = dsa_indexer_prepare_supported(
            *probe[:6], *probe[6:13], make_cache(args.pages)[0], args.key_only
        )
        if not ok:
            print(f"{t:>7}  unsupported: {reason}")
            continue
        us = bench_one(bencher, t, args.pages, args.max_pos, args.key_only)
        print(f"{t:>7}{us:>9.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
