# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Benchmark standalone fused Q/K RMSNorm + RoPE.

The default preserves the original NeoX in-place path; interleaved mode uses
Z-Image's adjacent-pair RoPE with out-of-place outputs.
"""

import functools

import torch
import triton

from aiter.ops.triton.rope.fused_qk_norm_rope_cached import (
    fused_qk_norm_rope_cached,
)
from op_tests.op_benchmarks.triton.utils.argparse import (
    get_do_bench_graph_kwargs,
    get_parser,
    get_rot_bufs_kwargs,
)
from op_tests.op_benchmarks.triton.utils.benchmark_utils import (
    get_caller_name_no_ext,
)
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)

_TOKENS = (256, 1024, 4096, 4128)
_POOL_KEYS = ["q", "k", "q_weight", "k_weight", "freqs"]
_OUT_POOL_KEYS = [*_POOL_KEYS, "q_out", "k_out"]


def _generate_inputs(tokens, query_heads, key_heads, head_dim, rotary_dim, rope_style):
    generator = torch.Generator(device="cuda").manual_seed(tokens)
    token_shape = (tokens,) if rope_style == "neox" else (1, tokens)
    q = torch.randn(
        *token_shape,
        query_heads,
        head_dim,
        generator=generator,
        device="cuda",
        dtype=torch.bfloat16,
    )
    k = torch.randn(
        *token_shape,
        key_heads,
        head_dim,
        generator=generator,
        device="cuda",
        dtype=torch.bfloat16,
    )
    q_weight = torch.randn(
        head_dim, generator=generator, device="cuda", dtype=torch.bfloat16
    )
    k_weight = torch.randn(
        head_dim, generator=generator, device="cuda", dtype=torch.bfloat16
    )
    angles = torch.randn(
        *token_shape,
        rotary_dim // 2,
        generator=generator,
        device="cuda",
        dtype=torch.float32,
    )
    if rope_style == "interleaved":
        freqs = torch.polar(torch.ones_like(angles), angles).contiguous()
    else:
        freqs = torch.cat((angles.cos(), angles.sin()), dim=-1).to(torch.bfloat16)
    inputs = (q, k, q_weight, k_weight, freqs)
    if rope_style == "interleaved":
        return *inputs, torch.empty_like(q), torch.empty_like(k)
    return inputs


def _fused(q, k, q_weight, k_weight, freqs, q_out=None, k_out=None, *, rope_style):
    if rope_style == "neox":
        return fused_qk_norm_rope_cached(q, k, q_weight, k_weight, freqs)
    return fused_qk_norm_rope_cached(
        q,
        k,
        q_weight,
        k_weight,
        freqs,
        rope_style=rope_style,
        q_out=q_out,
        k_out=k_out,
    )


def benchmark(tokens, provider, bencher, args):
    generate = functools.partial(
        _generate_inputs,
        tokens,
        args.query_heads,
        args.key_heads,
        args.head_dim,
        args.rotary_dim,
        args.rope_style,
    )
    pool_keys = _OUT_POOL_KEYS if args.rope_style == "interleaved" else _POOL_KEYS
    bencher.build_pool([generate], [pool_keys])
    function = functools.partial(_fused, rope_style=args.rope_style)
    return bencher.bench(function) * 1000


def run_benchmark(args):
    if args.rope_style == "neox" and args.query_heads != args.key_heads:
        raise ValueError("NeoX baseline requires equal Q/K head counts")
    if args.rotary_dim % 2 or not 0 < args.rotary_dim <= args.head_dim:
        raise ValueError("rotary_dim must be positive, even, and <= head_dim")
    x_values = [(args.M,)] if args.M else [(tokens,) for tokens in _TOKENS]
    report = triton.testing.Benchmark(
        x_names=["tokens"],
        x_vals=x_values,
        line_arg="provider",
        line_vals=["fused"],
        line_names=["fused"],
        styles=[("green", "-")],
        ylabel="Time (us)",
        plot_name=get_caller_name_no_ext(),
        args={
            "bencher": RotatingBufferBench.from_dict(
                {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
            ),
            "args": args,
        },
    )
    triton.testing.perf_report([report])(benchmark).run(
        save_path="." if args.output else None,
        print_data=True,
    )


def main():
    parser = get_parser(kernel_name="fused Q/K RMSNorm + cached RoPE")
    parser.add_argument("-M", type=int, default=None, help="Token count")
    parser.add_argument("--query-heads", type=int, default=56)
    parser.add_argument("--key-heads", type=int, default=56)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--rotary-dim", type=int, default=96)
    parser.add_argument("--rope-style", choices=("neox", "interleaved"), default="neox")
    parser.add_argument("--output", action="store_true", help="Save benchmark CSV")
    run_benchmark(parser.parse_args())


if __name__ == "__main__":
    main()
