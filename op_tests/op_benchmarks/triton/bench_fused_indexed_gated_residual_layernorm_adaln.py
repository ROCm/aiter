# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""
Time the fused DiT block transition against two Triton calls where available.
Use --rms-norm -G 9 -M 4144 -N 5376 for MiniMax-H3. --round-intermediate rounds the
gated product before the residual add in both providers.
Use --layer-scale --rms-norm -M 7710 -N 2048 for the H3 VAE. Compare with
compiled PyTorch on an fp32 residual and an fp16 branch. Add --out-dtype fp16
to give the next projection an fp16 input while keeping the residual in fp32.
"""

import functools
import sys

import torch
import triton

from aiter.ops.triton.fusions.fused_indexed_gated_residual import (
    fused_indexed_gated_residual,
)
from aiter.ops.triton.fusions.fused_indexed_gated_residual_layernorm_adaln import (
    fused_indexed_gated_residual_layernorm_adaln,
)
from aiter.ops.triton.fusions.fused_rmsnorm_indexed_adaln import (
    fused_rmsnorm_indexed_adaln,
)
from op_tests.op_benchmarks.triton.utils.argparse import (
    get_do_bench_graph_kwargs,
    get_parser,
    get_rot_bufs_kwargs,
    override_parser_action,
)
from op_tests.op_benchmarks.triton.utils.benchmark_utils import (
    get_caller_name_no_ext,
    print_vgpr,
)
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)
from op_tests.triton_tests.fusions.test_fused_indexed_gated_residual_layernorm_adaln import (
    layer_scale_reference,
    make,
    make_layer_scale,
)

try:
    from aiter.ops.triton.fusions.fused_rmsnorm_indexed_adaln import (
        fused_layernorm_indexed_adaln,
    )
except ImportError:
    fused_layernorm_indexed_adaln = None


def _providers(rms_norm, layer_scale=False):
    if layer_scale:
        return ("fused", "compiled")
    if rms_norm or fused_layernorm_indexed_adaln is not None:
        return ("fused", "two_kernels")
    return ("fused",)


# [M, N] arrays moved: fused reads residual and x and writes h and out; the
# two-kernel path also re-reads h.
_ARRAYS = {"fused": 4, "two_kernels": 5}
# (tokens, hidden): Wan 2.1 14B and 1.3B at 720p / 81 frames, Qwen-Image and
# FLUX.1 at 1024x1024, SD3.5 at 1024x1024 and 512x512.
_SHAPES = (
    (32760, 5120),
    (32760, 1536),
    (4096, 3072),
    (4608, 3072),
    (4096, 1536),
    (1024, 1536),
)

_OUT_VAL_KEYS = ["residual", "x", "gate", "shift", "scale", "indices"]


def _generate_pool_inputs(M, N, args):
    inputs = make(M, N, args.G, torch.bfloat16, "cuda", runs=not args.scattered)
    if args.rms_norm:
        weight = torch.randn(N, dtype=torch.bfloat16, device="cuda")
        return (*inputs, weight)
    return inputs


def _fused_fn(residual, x, gate, shift, scale, indices, *, weight=None, rounded):
    return fused_indexed_gated_residual_layernorm_adaln(
        residual,
        x,
        gate,
        shift,
        scale,
        indices,
        eps=1e-5 if weight is not None else 1e-6,
        weight=weight,
        rms_norm=weight is not None,
        round_intermediate=rounded,
    )


def _two_kernels_fn(residual, x, gate, shift, scale, indices, *, weight=None, rounded):
    h = fused_indexed_gated_residual(
        residual, x, gate, indices, round_intermediate=rounded
    )
    if weight is not None:
        return (
            fused_rmsnorm_indexed_adaln(h, weight, shift, scale, indices, eps=1e-5),
            h,
        )
    return fused_layernorm_indexed_adaln(h, shift, scale, indices), h


_FNS = {"fused": _fused_fn, "two_kernels": _two_kernels_fn}


def _layer_scale_fn(residual, x, gate, weight, *, rms_norm, out_dtype):
    return fused_indexed_gated_residual_layernorm_adaln(
        residual,
        x,
        gate,
        weight=weight,
        rms_norm=rms_norm,
        eps=1e-5,
        out_dtype=out_dtype,
    )


def bench_fn_impl(bencher, M, N, provider, metric, args):
    if args.layer_scale:
        gen = functools.partial(make_layer_scale, M, N, torch.float16, "cuda")
        keys = ["residual", "x", "gate", "weight"]
        rot_bufs = bencher.build_pool([gen], [keys])
        fn = (
            _layer_scale_fn
            if provider == "fused"
            else torch.compile(layer_scale_reference, fullgraph=True)
        )
        out_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(args.out_dtype)
        call = functools.partial(fn, rms_norm=args.rms_norm, out_dtype=out_dtype)
        # Count the branch, the residual and the two outputs.
        mem = (
            M
            * N
            * (
                rot_bufs[0]["x"].element_size()
                + 2 * rot_bufs[0]["residual"].element_size()
                + (out_dtype or rot_bufs[0]["residual"].dtype).itemsize
            )
        )
    else:
        gen = functools.partial(_generate_pool_inputs, M, N, args)
        keys = _OUT_VAL_KEYS + (["weight"] if args.rms_norm else [])
        rot_bufs = bencher.build_pool([gen], [keys])
        mem = _ARRAYS[provider] * M * N * rot_bufs[0]["residual"].element_size()
        call = functools.partial(_FNS[provider], rounded=args.round_intermediate)
    ms = bencher.bench(call)
    if metric == "time":
        return ms * 1000  # us
    if metric == "bandwidth":
        return mem / (ms * 1e-3) * 1e-9  # GB/s
    raise ValueError(f"unknown metric {metric}")


def run_benchmark(args):
    providers = (
        _providers(args.rms_norm, args.layer_scale)
        if args.provider == "all"
        else (args.provider,)
    )
    metrics = ("time", "bandwidth") if args.metric == "all" else (args.metric,)
    line_vals = [f"{p}_{m}" for m in metrics for p in providers]
    if args.M:
        x_vals = [(args.M, args.N)]
    elif args.layer_scale:
        x_vals = [(m, args.N or 2048) for m in (1285, 7710, 10280)]
    elif args.N:
        x_vals = [(m, args.N) for m, _ in _SHAPES]
    else:
        x_vals = list(_SHAPES)

    benchmark = triton.testing.Benchmark(
        x_names=["M", "N"],
        x_vals=x_vals,
        line_arg="provider",
        line_vals=line_vals,
        line_names=line_vals,
        styles=[
            ("red", "-"),
            ("blue", "-"),
            ("green", "-"),
            ("yellow", "-"),
            ("black", "-"),
            ("cyan", "-"),
        ][: len(line_vals)],
        ylabel="",
        plot_name=get_caller_name_no_ext()
        + ("_rms" if args.rms_norm else "")
        + ("_rounded" if args.round_intermediate else "")
        + (f"_{args.out_dtype}" if args.out_dtype else "")
        + (
            "_layer_scale"
            if args.layer_scale
            else "_scattered" if args.scattered else "_runs"
        ),
        args={},
    )

    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )

    @triton.testing.perf_report([benchmark])
    def bench_fn(M, N, provider):
        name, metric = provider.rsplit("_", 1)
        return bench_fn_impl(bencher, M, N, name, metric, args)

    bench_fn.run(save_path="." if args.o else None, print_data=True)


def parse_args():
    parser = get_parser(kernel_name="fused indexed gated residual layernorm adaln")
    parser.add_argument(
        "--layer-scale",
        action="store_true",
        help="Use a channel gate, fp16 branch and fp32 residual",
    )
    parser.add_argument(
        "--out-dtype",
        choices=["fp16", "bf16"],
        help="Normalized output dtype for --layer-scale (default: fp32)",
    )
    parser.add_argument("--rms-norm", action="store_true", help="Use weighted RMSNorm")
    parser.add_argument(
        "--round-intermediate",
        action="store_true",
        help="Round the gated product before the add",
    )
    parser.add_argument("-M", type=int, default=None, help="Number of tokens")
    parser.add_argument("-N", type=int, default=None, help="Hidden size")
    parser.add_argument("-G", type=int, default=1, help="Table rows")
    parser.add_argument(
        "--scattered",
        action="store_true",
        help="Random index per token instead of runs of one index",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="all",
        choices=["fused", "two_kernels", "compiled", "all"],
        help="compiled PyTorch is available only for --layer-scale",
    )
    override_parser_action(
        parser,
        action="--metric",
        choices=["all", "time", "bandwidth"],
        default="all",
        help="Metric to report (default: all)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=25,
        help="Unused: RotatingBufferBench.bench's warmup is controlled by "
        "--graph-warmup-iters. Kept for CLI compatibility.",
    )
    parser.add_argument(
        "--rep",
        type=int,
        default=100,
        help="Unused: RotatingBufferBench.bench's replay count is a fixed "
        "constant, not an adaptive rep target. Kept for CLI compatibility.",
    )
    parser.add_argument(
        "-print_vgpr",
        action="store_true",
        default=False,
        help="Print VGPR usage for Triton kernels",
    )
    parser.add_argument(
        "-o", action="store_true", default=False, help="Write results to a CSV file"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.out_dtype and not args.layer_scale:
        raise SystemExit("--out-dtype requires --layer-scale")
    if args.layer_scale and (args.G != 1 or args.scattered or args.round_intermediate):
        raise SystemExit("--layer-scale uses one vector and the default rounding mode")
    if args.provider != "all" and args.provider not in _providers(
        args.rms_norm, args.layer_scale
    ):
        raise SystemExit(f"Provider {args.provider} is unavailable for this mode")
    if args.M and not args.N:
        raise SystemExit("-M needs -N")
    if args.print_vgpr:
        print(
            "Retrieving VGPR usage for fused_indexed_gated_residual_layernorm_adaln..."
        )
        print_vgpr(lambda: run_benchmark(args), get_caller_name_no_ext())
        return 0
    run_benchmark(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
