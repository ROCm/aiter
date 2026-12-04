import functools
import math

import torch
import triton

from aiter import logger
from aiter.ops.triton.gemm.basic.gemm_afp4wfp4 import (
    gemm_afp4wfp4 as triton_gemm_afp4wfp4,
)
from aiter.ops.triton.gemm.basic.gemm_afp4wfp4 import (
    gemm_afp4wfp4_preshuffle,
    gemm_afp4wfp4_preshuffled_scales,
)
from aiter.ops.triton.utils._triton import arch_info
from op_tests.op_benchmarks.triton.utils.argparse import (
    add_argparse_ff,
    get_do_bench_graph_kwargs,
    get_ff_args,
    get_parser,
    get_rot_bufs_kwargs,
)
from op_tests.op_benchmarks.triton.utils.benchmark_utils import (
    get_model_benchmark_object,
    get_shape_benchmark_object,
    print_vgpr,
)
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)
from op_tests.triton_tests.gemm.basic.test_gemm_afp4wfp4 import (
    generate_gemm_afp4wfp4_inputs,
)


def _scale_only_supported(M: int, K: int) -> bool:
    return M >= 32 and K % 256 == 0


def _drop_unsupported_scale_only_shapes(benchmark, shape_mks):
    """Remove the generated shapes that --preshuffle-scales cannot run."""
    supported, skipped = [], []
    for shape in benchmark.x_vals:
        if all(_scale_only_supported(M, K) for M, K in shape_mks(shape)):
            supported.append(shape)
        else:
            skipped.append(shape)
    if skipped and not supported:
        raise ValueError(
            "--preshuffle-scales requires M >= 32 and K divisible by 256; "
            f"no shape is supported: {skipped}"
        )
    if skipped:
        logger.warning(
            "--preshuffle-scales skips shapes with M < 32 or K not divisible by 256: %s",
            skipped,
        )
    benchmark.x_vals = supported


def _model_layer_nk(layer, hidden_dim, intermediate_dim, args):
    if layer == "fc1":
        N = intermediate_dim if args.no_glu else intermediate_dim * 2
        # Divide N by tensor parallel
        return math.ceil(N / args.tp), hidden_dim
    # fc2: divide K by tensor parallel
    return hidden_dim, math.ceil(intermediate_dim / args.tp)


def bench_gemm_fn(
    bencher: RotatingBufferBench,
    M: int,
    N: int,
    K: int,
    metric: str,
    layout: str,
    preshuffle: bool,
    preshuffle_scales: bool,
    gluon: bool,
):
    if preshuffle_scales and not _scale_only_supported(M, K):
        raise ValueError(
            "--preshuffle-scales requires M >= 32 and K divisible by 256; "
            f"got M={M}, N={N}, K={K}"
        )
    c_dtype = torch.bfloat16

    _p_gen = functools.partial(
        generate_gemm_afp4wfp4_inputs,
        M,
        N,
        K,
        c_dtype,
        layout=layout,
        output=True,
        shuffle_scales_fg=preshuffle or preshuffle_scales,
        shuffle_weight_fg=preshuffle,
    )
    # The generator aliases each unshuffled tensor when its shuffle flag is false.
    # Only the weight-and-scale wrapper uses the x_fp4/w_preshuf argument names.
    x_key = "x_fp4" if preshuffle else "x"
    w_key = "w_preshuf" if preshuffle else "w"
    _out_vals_keys = [x_key, "_", w_key, "_", "_", "x_scales", "w_scales", "_", "y"]

    rot_bufs = bencher.build_pool([_p_gen], [_out_vals_keys])

    if preshuffle:
        kernel_fn = functools.partial(gemm_afp4wfp4_preshuffle, dtype=c_dtype)
    elif preshuffle_scales:
        kernel_fn = functools.partial(gemm_afp4wfp4_preshuffled_scales, dtype=c_dtype)
    elif gluon:
        kernel_fn = functools.partial(
            triton_gemm_afp4wfp4, dtype=c_dtype, backend="gluon"
        )
    else:
        kernel_fn = functools.partial(triton_gemm_afp4wfp4, dtype=c_dtype)

    # flops
    flops = 2.0 * M * N * K
    # memory transfer. x/w are e2m1, packed two values per byte, so the byte
    # count is K // 2 wide; the mx scale tensors keep their own numel (one
    # scale per 32 K-elements, which doesn't reduce to a clean M/N/K product).
    mem_read = (M * K // 2) * rot_bufs[0][x_key].element_size() + (
        N * K // 2
    ) * rot_bufs[0][w_key].element_size()
    mem_read += (
        rot_bufs[0]["x_scales"].numel() * rot_bufs[0]["x_scales"].element_size()
        + rot_bufs[0]["w_scales"].numel() * rot_bufs[0]["w_scales"].element_size()
    )
    mem_write = (M * N) * rot_bufs[0]["y"].element_size()
    mem = mem_read + mem_write

    ms = bencher.bench(kernel_fn)
    # Return exactly one scalar depending on which metric is active
    if metric == "time":
        return ms
    elif metric == "throughput":
        tflops = flops / ms * 1e-9
        return tflops
    elif metric == "bandwidth":
        bandwidth = mem / (ms * 1e-3) * 1e-9  # GB/s
        return bandwidth
    else:
        raise ValueError("Unknown metric: " + metric)


def run_benchmark(args, defaults):
    assert not (args.shape and args.model) or not (
        args.shape and args.M
    ), "User can specify --shape or --model MODEL -M VAL exclusively"
    if args.model:
        unsupported_args = []
        for arg in unsupported_args:
            if getattr(args, arg, None) != getattr(defaults, arg, None):
                raise RuntimeError(
                    f"Argument '{arg}' is not supported for benchmarking with the --model flag."
                )
        run_model_benchmark(args)
    else:
        unsupported_args = [
            "fc1",
            "fc2",
            "no_glu",
        ]
        for arg in unsupported_args:
            if getattr(args, arg, None) != getattr(defaults, arg, None):
                raise RuntimeError(
                    f"Argument '{arg}' is not supported for benchmarking without the --model flag."
                )
        run_shape_benchmark(args)


def run_model_benchmark(args):
    benchmark = get_model_benchmark_object("GEMM MXFP4 x MXFP4 Benchmark", args)
    if args.preshuffle_scales:
        _drop_unsupported_scale_only_shapes(
            benchmark,
            lambda shape: [
                (shape[0], _model_layer_nk(layer, shape[1], shape[2], args)[1])
                for layer in benchmark.line_vals
            ],
        )

    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )

    @triton.testing.perf_report([benchmark])
    def bench_gemm_afp4wfp4(
        M, hidden_dim, intermediate_dim, metric, layer, model_name=None, **kwargs
    ):
        N, K = _model_layer_nk(layer, hidden_dim, intermediate_dim, args)
        return bench_gemm_fn(
            bencher,
            M,
            N,
            K,
            metric,
            args.layout,
            args.preshuffle,
            args.preshuffle_scales,
            args.gluon,
        )

    bench_gemm_afp4wfp4.run(save_path="." if args.o else None, print_data=True)


def run_shape_benchmark(args):
    benchmark = get_shape_benchmark_object("GEMM MXFP4 x MXFP4 Benchmark", args)
    # bench_gemm_fn rejects an unsupported --shape or -M.
    if args.preshuffle_scales and args.M is None:
        _drop_unsupported_scale_only_shapes(
            benchmark, lambda shape: [(shape[0], shape[2])]
        )

    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )

    @triton.testing.perf_report([benchmark])
    def bench_gemm_afp4wfp4(M, N, K, metric, model_name=None, **kwargs):
        return bench_gemm_fn(
            bencher,
            M,
            N,
            K,
            metric,
            args.layout,
            args.preshuffle,
            args.preshuffle_scales,
            args.gluon,
        )

    bench_gemm_afp4wfp4.run(save_path="." if args.o else None, print_data=True)


def parse_args(args: list[str] | None = None):
    parser = get_parser("MXFP4 x MXFP4 GEMM")
    parser = add_argparse_ff(parser)
    shuffle_group = parser.add_mutually_exclusive_group()
    shuffle_group.add_argument(
        "--shuffle",
        "--preshuffle",
        action="store_true",
        dest="preshuffle",
        help="Preshuffle weight and scales (gfx1250: Gluon gemm_mxfp4_preshuffle_gfx1250; else Triton).",
    )
    shuffle_group.add_argument(
        "--shuffle-s",
        "--preshuffle-scales",
        action="store_true",
        dest="preshuffle_scales",
        default=False,
        help="Preshuffle scales only, with unshuffled weights (Triton; M >= 32, K divisible by 256).",
    )
    parser.add_argument(
        "--gluon",
        action="store_true",
        help="Use Gluon non-preshuffle kernel (ignored if --shuffle/--preshuffle is set).",
    )
    parsed_args, defaults = get_ff_args(parser, args=args)
    if parsed_args.preshuffle_scales and (
        parsed_args.gluon or parsed_args.backend == "gluon"
    ):
        parser.error(
            "--preshuffle-scales uses the Triton kernel; Gluon is not supported"
        )
    return parsed_args, defaults


def main(args: list[str] | None = None) -> None:
    assert arch_info.is_fp4_avail(), "MXFP4 is not available on this architecture"

    parsed_args, defaults = parse_args(args=args)
    if parsed_args.print_vgpr:
        print("Retrieving VGPR usage for Triton kernels...")
        fun = lambda: run_benchmark(parsed_args, defaults)
        print_vgpr(fun, "GEMM")
        return
    run_benchmark(parsed_args, defaults)


if __name__ == "__main__":
    main()
