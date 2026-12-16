# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Benchmark standalone Q/K RMSNorm + RoPE against its eager expression.

The defaults use Z-Image's full-head adjacent-pair RoPE and 30 query/key heads.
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

_PROVIDERS = ("fused", "eager")
_TOKENS = (256, 1024, 4096, 4128)
_POOL_KEYS = ["q", "k", "q_weight", "k_weight", "freqs", "q_out", "k_out"]


def _generate_inputs(tokens, query_heads, key_heads, head_dim):
    generator = torch.Generator(device="cuda").manual_seed(tokens)
    q = torch.randn(
        1,
        tokens,
        query_heads,
        head_dim,
        generator=generator,
        device="cuda",
        dtype=torch.bfloat16,
    )
    k = torch.randn(
        1,
        tokens,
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
        1,
        tokens,
        head_dim // 2,
        generator=generator,
        device="cuda",
        dtype=torch.float32,
    )
    freqs = torch.polar(torch.ones_like(angles), angles).contiguous()
    return q, k, q_weight, k_weight, freqs, torch.empty_like(q), torch.empty_like(k)


def _fused(q, k, q_weight, k_weight, freqs, q_out, k_out):
    return fused_qk_norm_rope_cached(
        q,
        k,
        q_weight,
        k_weight,
        freqs,
        rope_style="interleaved",
        q_out=q_out,
        k_out=k_out,
    )


def _eager(q, k, q_weight, k_weight, freqs, q_out, k_out):
    def norm_rope(x, weight):
        dim = x.shape[-1]
        normed = torch.nn.functional.rms_norm(x.float(), (dim,), weight.float(), 1e-5)
        complex_x = torch.view_as_complex(normed.reshape(*normed.shape[:-1], -1, 2))
        return (
            torch.view_as_real(complex_x * freqs.unsqueeze(2)).flatten(-2).to(x.dtype)
        )

    return norm_rope(q, q_weight), norm_rope(k, k_weight)


def benchmark(tokens, provider, bencher, args):
    generate = functools.partial(
        _generate_inputs, tokens, args.query_heads, args.key_heads, args.head_dim
    )
    bencher.build_pool([generate], [_POOL_KEYS])
    function = _fused if provider == "fused" else _eager
    return bencher.bench(function) * 1000


def run_benchmark(args):
    x_values = [(args.M,)] if args.M else [(tokens,) for tokens in _TOKENS]
    report = triton.testing.Benchmark(
        x_names=["tokens"],
        x_vals=x_values,
        line_arg="provider",
        line_vals=list(_PROVIDERS),
        line_names=list(_PROVIDERS),
        styles=[("green", "-"), ("blue", "-")],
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
    parser.add_argument("--query-heads", type=int, default=30)
    parser.add_argument("--key-heads", type=int, default=30)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--output", action="store_true", help="Save benchmark CSV")
    run_benchmark(parser.parse_args())


if __name__ == "__main__":
    main()
