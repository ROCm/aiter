import argparse
import functools
import math

import torch
import triton

from aiter.ops.triton.gemm.basic.gemm_a16w16_gated import gemm_a16w16_gated
from op_tests.op_benchmarks.triton.utils.argparse import (
    add_argparse_ff,
    get_do_bench_graph_kwargs,
    get_ff_args,
    get_parser,
    get_rot_bufs_kwargs,
)
from op_tests.op_benchmarks.triton.utils.benchmark_utils import (
    get_caller_name_no_ext,
    get_model_benchmark_object,
    get_shape_benchmark_object,
    print_vgpr,
)
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)
from op_tests.triton_tests.gemm.basic.test_gemm_a16w16_gated import (
    generate_gemm_a16w16_gated_inputs,
)


def bench_gemm_fn(
    bencher: RotatingBufferBench,
    M: int,
    N: int,
    K: int,
    metric: str,
    layout: str,
    activation: str | None = None,
    bias: bool = False,
    gate_first: bool = True,
    c_dtype: torch.dtype = torch.bfloat16,
):

    def _p_gen():
        # Give every rotating buffer its own bias, like the other operands.
        x, w, out_dtype, y = generate_gemm_a16w16_gated_inputs(
            M, N, K, c_dtype, layout=layout, output=True
        )
        bias_tensor = torch.randn((N,), dtype=c_dtype, device="cuda") if bias else None
        return x, w, bias_tensor, out_dtype, y

    _out_vals_keys = ["x", "w", "bias", "_", "y"]

    rot_bufs = bencher.build_pool([_p_gen], [_out_vals_keys])

    kernel_fn = functools.partial(
        gemm_a16w16_gated, dtype=c_dtype, activation=activation, gate_first=gate_first
    )

    # flops: N is pre-gating dimension, output is N//2
    flops = 2.0 * M * N * K
    # memory transfer
    mem_read = (M * K) * rot_bufs[0]["x"].element_size() + (N * K) * rot_bufs[0][
        "w"
    ].element_size()
    if bias:
        mem_read += N * rot_bufs[0]["bias"].element_size()
    mem_write = (M * N // 2) * rot_bufs[0]["y"].element_size()
    mem = mem_read + mem_write

    ms = bencher.bench(kernel_fn)

    if metric == "time":
        return ms
    elif metric == "throughput":
        return flops / ms * 1e-9
    elif metric == "bandwidth":
        return mem / (ms * 1e-3) * 1e-9
    else:
        raise ValueError("Unknown metric: " + metric)


def run_benchmark(args, defaults):
    assert not (args.shape and args.model) or not (
        args.shape and args.M
    ), "User can specify --shape or --model MODEL -M VAL exclusively"
    if args.model:
        run_model_benchmark(args)
    else:
        run_shape_benchmark(args)


def run_model_benchmark(args):
    benchmark = get_model_benchmark_object(get_caller_name_no_ext(), args)

    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )

    @triton.testing.perf_report([benchmark])
    def bench_fn(M, hidden_dim, intermediate_dim, metric, layer, **kwargs):
        if layer == "fc1":
            if args.no_glu:
                N, K = intermediate_dim, hidden_dim
            else:
                N, K = intermediate_dim * 2, hidden_dim
            N = math.ceil(N / args.tp)
        elif layer == "fc2":
            N, K = hidden_dim, intermediate_dim
            K = math.ceil(K / args.tp)

        return bench_gemm_fn(
            bencher,
            M,
            N,
            K,
            metric,
            args.layout,
            activation=args.activation,
            bias=args.bias,
            gate_first=args.gate_first,
            c_dtype=getattr(torch, args.dtype),
        )

    bench_fn.run(save_path="." if args.o else None, print_data=True)


def run_shape_benchmark(args):
    benchmark = get_shape_benchmark_object(get_caller_name_no_ext(), args)

    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )

    @triton.testing.perf_report([benchmark])
    def bench_fn(M, N, K, metric, model_name=None, **kwargs):
        N = math.ceil(N / args.tp)
        return bench_gemm_fn(
            bencher,
            M,
            N,
            K,
            metric,
            args.layout,
            activation=args.activation,
            bias=args.bias,
            gate_first=args.gate_first,
            c_dtype=getattr(torch, args.dtype),
        )

    bench_fn.run(save_path="." if args.o else None, print_data=True)


def parse_args(args=None):
    parser = get_parser(kernel_name="A16W16 Gated GEMM")
    parser = add_argparse_ff(parser)
    parser.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    parser.add_argument(
        "--activation",
        type=str,
        default=None,
        help="Activation function for gating (silu, gelu, relu, etc.)",
    )
    parser.add_argument(
        "--bias",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Add an (N,) bias to the pre-gating output before the activation",
    )
    parser.add_argument(
        "--gate-first",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use the first half of the output as the gate (SwiGLU style). "
        "Pass --no-gate-first to gate on the second half, as in diffusers GEGLU",
    )
    return get_ff_args(parser, args=args)


def main(args=None):
    parsed_args, defaults = parse_args(args=args)
    if parsed_args.print_vgpr:
        print("Retrieving VGPR usage for Triton kernels...")
        fun = lambda: run_benchmark(parsed_args, defaults)
        print_vgpr(fun, get_caller_name_no_ext())
        return
    run_benchmark(parsed_args, defaults)


if __name__ == "__main__":
    main()
