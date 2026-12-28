# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""
Benchmark for fused_gemm_a16w16_rope_cache: the QKV GEMM, NeoX RoPE, the static
FP8 Q quant and the FP8 K/V cache write in one launch.

--unfused times the chain that the kernel replaces, not the kernel:
gemm_a16w16, fused_qk_rope_reshape_and_cache, static_per_tensor_quant_fp8_i8.

Default shapes are the gpt-oss-120b attention layer at TP1 (K=2880,
64 Q heads, 8 KV heads, head size 64) for decode and prefill batches.

Usage Example:
    python bench_fused_gemm_a16w16_rope_cache.py -M 16
    python bench_fused_gemm_a16w16_rope_cache.py -M 16 --unfused
"""

import functools

import torch

from aiter.ops.triton.fusions.fused_kv_cache import fused_qk_rope_reshape_and_cache
from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16
from aiter.ops.triton.gemm.fused.fused_gemm_a16w16_rope_cache import (
    fused_gemm_a16w16_rope_cache,
)
from aiter.ops.triton.quant.quant import static_per_tensor_quant_fp8_i8
from aiter.ops.triton.utils.types import e4m3_dtype
from op_tests.op_benchmarks.triton.bench_fused_gemm_commons import (
    metric_to_scalar,
    run_fused_benchmark,
)
from op_tests.op_benchmarks.triton.utils.argparse import (
    add_argparse_ff,
    get_ff_args,
    get_parser,
)
from op_tests.op_benchmarks.triton.utils.benchmark_utils import (
    get_caller_name_no_ext,
    print_vgpr,
)
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)
from op_tests.triton_tests.gemm.fused.test_fused_gemm_a16w16_rope_cache import (
    generate_fused_gemm_a16w16_rope_cache_inputs,
)

dimension = ["M", "K", "QH", "KH", "D"]
kernel_name = "Fused A16W16 GEMM + RoPE + FP8 KV-cache write"
kernel_label = "fused_gemm_a16w16_rope_cache"
shape = "(M, K, QH, KH, D)"

_FUSED_KEYS = [
    "x",
    "w",
    "bias",
    "positions",
    "cos_sin_cache",
    "slot_mapping",
    "key_cache",
    "value_cache",
    "q_scale",
    "k_scale",
    "v_scale",
]
# The Triton RoPE reads separate cos and sin tables, not cos_sin_cache.
_TRITON_KEYS = [
    "x",
    "w",
    "bias",
    "positions",
    "cos",
    "sin",
    "slot_mapping",
    "key_cache",
    "value_cache",
    "q_scale",
    "k_scale",
    "v_scale",
]


def _generate_pool_inputs(M, K, QH, KH, D, unfused):
    (
        x,
        w,
        bias,
        positions,
        cos_sin_cache,
        slot_mapping,
        key_cache,
        value_cache,
        q_scale,
        k_scale,
        v_scale,
    ) = generate_fused_gemm_a16w16_rope_cache_inputs(M, K, QH, KH, D)
    if not unfused:
        return (
            x,
            w,
            bias,
            positions,
            cos_sin_cache,
            slot_mapping,
            key_cache,
            value_cache,
            q_scale,
            k_scale,
            v_scale,
        )
    cos = cos_sin_cache[:, None, None, : D // 2].to(torch.bfloat16)
    sin = cos_sin_cache[:, None, None, D // 2 :].to(torch.bfloat16)
    return (
        x,
        w,
        bias,
        positions,
        cos,
        sin,
        slot_mapping,
        key_cache,
        value_cache,
        q_scale,
        k_scale,
        v_scale,
    )


def _triton_chain(
    x,
    w,
    bias,
    positions,
    cos,
    sin,
    slot_mapping,
    key_cache,
    value_cache,
    q_scale,
    k_scale,
    v_scale,
    QH,
    KH,
    D,
):
    M = x.shape[0]
    qkv = gemm_a16w16(x, w, bias, backend="triton")
    q, k, v = qkv.split([QH * D, KH * D, KH * D], dim=-1)
    q = fused_qk_rope_reshape_and_cache(
        q.view(M, QH, D),
        k.view(M, KH, D),
        v.view(M, KH, D),
        key_cache,
        value_cache,
        slot_mapping,
        positions,
        cos,
        sin,
        k_scale,
        v_scale,
        is_neox=True,
        flash_layout=True,
        output_zeros=False,
    )[0]
    q_fp8 = torch.empty((M, QH * D), dtype=e4m3_dtype, device=x.device)
    return static_per_tensor_quant_fp8_i8(q_fp8, q.view(M, QH * D), q_scale)


def bench_fn(
    bencher: RotatingBufferBench,
    M: int,
    K: int,
    QH: int,
    KH: int,
    D: int,
    metric: str,
    unfused: bool = False,
):
    """Single-shape timing, fused or (with ``unfused``) the chain it replaces."""
    _p_gen = functools.partial(_generate_pool_inputs, M, K, QH, KH, D, unfused)
    bencher.build_pool([_p_gen], [_TRITON_KEYS if unfused else _FUSED_KEYS])

    N = (QH + 2 * KH) * D
    flops = 2.0 * M * N * K
    # Bytes the fused kernel must move: X, W, bias, positions and rope rows in;
    # Q as FP8, and K and V as FP8 into the cache, out.
    mem = (M * K + N * K + N) * 2 + M * 8 + M * D * 4 + M * (QH + 2 * KH) * D

    if unfused:
        kernel_fn = functools.partial(_triton_chain, QH=QH, KH=KH, D=D)
    else:
        kernel_fn = functools.partial(
            fused_gemm_a16w16_rope_cache,
            num_q_heads=QH,
            num_kv_heads=KH,
            head_size=D,
        )
    ms = bencher.bench(kernel_fn)

    return metric_to_scalar(metric, ms, flops, mem)


def get_x_vals(args=None):
    """Default (M, K, QH, KH, D): gpt-oss-120b attention at TP1, decode to prefill."""
    m_vals = [args.M] if args is not None and args.M else [1, 16, 64, 128, 512, 2048]
    return [(m, 2880, 64, 8, 64) for m in m_vals]


def main(args: list[str] | None = None) -> None:
    parser = add_argparse_ff(get_parser(kernel_name=kernel_name))
    parser.add_argument(
        "--unfused",
        action="store_true",
        help="Time the chain that the op replaces: gemm_a16w16 + "
        "fused_qk_rope_reshape_and_cache + FP8 Q quant.",
    )
    parsed_args, defaults = get_ff_args(parser, args=args)
    plot_name = get_caller_name_no_ext()
    run = lambda: run_fused_benchmark(
        parsed_args,
        defaults,
        kernel_label,
        shape,
        dimension,
        functools.partial(bench_fn, unfused=parsed_args.unfused),
        get_x_vals,
        plot_name,
    )
    if parsed_args.print_vgpr:
        print("Retrieving VGPR usage for Triton kernels...")
        print_vgpr(run, plot_name)
        return
    run()


if __name__ == "__main__":
    main()
