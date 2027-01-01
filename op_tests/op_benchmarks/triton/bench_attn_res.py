# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Benchmark for the attention-residual (residual candidate gating) kernel.

Sweeps the two residual layouts over (N tokens, D hidden, L candidates) and
reports time and effective HBM bandwidth.

Usage (from the repository root):
  python op_tests/op_benchmarks/triton/bench_attn_res.py
  python op_tests/op_benchmarks/triton/bench_attn_res.py --layout packed
  python op_tests/op_benchmarks/triton/bench_attn_res.py -N 8192 -D 7168 -L 8
  python op_tests/op_benchmarks/triton/bench_attn_res.py --metric bandwidth --onorm
  python op_tests/op_benchmarks/triton/bench_attn_res.py --op gate --add-hidden
  python op_tests/op_benchmarks/triton/bench_attn_res.py --op gate --add-hidden2
  python op_tests/op_benchmarks/triton/bench_attn_res.py --op gate --close-block
  python op_tests/op_benchmarks/triton/bench_attn_res.py --op gate --sweep decode
  python op_tests/op_benchmarks/triton/bench_attn_res.py --op gate --backend gluon
  python op_tests/op_benchmarks/triton/bench_attn_res.py --op inplace --backend gluon
  python op_tests/op_benchmarks/triton/bench_attn_res.py --op inplace --backend gluon --prepare
  python op_tests/op_benchmarks/triton/bench_attn_res.py --op standalone -N 7147 -L 9

For standalone BF16, L counts the prefix and L-1 live blocks. Each call
also reads a delta and writes back the updated prefix.

Bandwidth uses the MINIMUM required traffic (read each residual once + write
the output once) for every layout, so a faster configuration always reports a
higher number. The sequence layout runs a two-pass kernel and therefore reads
the residual twice; its real HBM throughput is about 2x the reported value.
"""

import functools
import sys

import torch
import triton

from aiter.ops.triton.fusions.attn_res import (
    attn_res_fwd,
    attn_res_gate,
    attn_res_inplace,
    attn_res_schedule,
)
from aiter.ops.triton.utils._triton.arch_info import get_arch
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
from op_tests.triton_tests.fusions.test_attn_res import (
    generate_attn_res_gate_inputs,
    generate_attn_res_inputs,
)
from op_tests.triton_tests.fusions.test_attn_res_gfx1250 import (
    _model,
    generate_attn_res_standalone_inputs,
)


def _generate_attn_res_gate_pool_inputs(N, D, L, dtype, with_add, with_add2, onorm):
    prefix, block_residual, score_weight, add_hidden, add_hidden2 = (
        generate_attn_res_gate_inputs(
            N, D, L, dtype, with_add=with_add, with_add2=with_add2
        )
    )
    output_rms_weight = torch.randn(D, dtype=dtype, device="cuda") if onorm else None
    return (
        prefix,
        block_residual,
        score_weight,
        add_hidden,
        add_hidden2,
        output_rms_weight,
    )


def _generate_attn_res_fwd_pool_inputs(N, D, L, dtype, with_onorm, layout):
    query, residuals, rms_weight, output_rms_weight = generate_attn_res_inputs(
        N, D, L, dtype, with_onorm=with_onorm
    )
    if layout == "packed":
        residuals = torch.stack(residuals, dim=-2).contiguous()
    return query, residuals, rms_weight, output_rms_weight


arg_to_torch_dtype = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
}

_LAYOUTS = ("sequence", "packed")


# Prefill-sized token counts, plus the decode range where the grid is small
# enough that launch overhead and occupancy, not bandwidth, set the runtime.
_PREFILL_TOKENS = (1166, 8192, 16384)
_DECODE_TOKENS = (1, 2, 4, 8, 16, 32, 64, 128)


def get_benchmark_shapes(args):
    """Return [(N, D, L), ...] for the current CLI args."""
    if args.op == "standalone":
        sizes = (args.N,) if args.N is not None else (240, 512, 1707, 1952, 3500, 7147)
        candidates = (args.L,) if args.L is not None else (2, 3, 6, 7, 8, 9)
        return [(n, 7168, count) for n in sizes for count in candidates]
    if args.N and args.D and args.L and args.op != "inplace":
        return [(args.N, args.D, args.L)]
    tokens = ()
    if args.sweep in ("decode", "all"):
        tokens += _DECODE_TOKENS
    if args.sweep in ("prefill", "all"):
        tokens += _PREFILL_TOKENS
    if args.op == "inplace":  # the model sets D = 7168 and up to 8 blocks
        return [(N, 7168, 9) for N in ((args.N,) if args.N else tokens)]
    return [(N, 7168, L) for N in tokens for L in (2, 4, 8)]


def _bench_inplace_forward(N, args):
    """ms of one 187-call attn_res_inplace forward (the gfx1250 test model)."""
    # One forward is 187 launches, so a graph holds a few forwards, not 1000.
    bencher = RotatingBufferBench.from_dict(
        {
            **get_rot_bufs_kwargs(args),
            **get_do_bench_graph_kwargs(args),
            "max_pool_len": 8,
            "kernels_per_graph": 8,
        }
    )
    calls = _model(N, seed=0)[0]
    # Warmup and capture run on different streams. Each owns its scratch.
    schedules = {}
    bencher.build_pool(
        [lambda: _model(N, seed=0)[1:]],
        [["deltas", "prefix", "blocks"]],
        inp_gen_fixed_fns=[lambda: (calls,)],
        inp_fixed_keys=[["calls"]],
    )

    def _run(calls, deltas, prefix, blocks):
        sched = None
        if args.backend == "gluon":
            stream = torch.cuda.current_stream()
            if stream not in schedules:
                schedules[stream] = attn_res_schedule(
                    calls, num_tokens=N if args.prepare else None
                )
            sched = schedules[stream]
        for i, c in enumerate(calls):
            attn_res_inplace(
                prefix,
                deltas[i],
                blocks,
                c["norm_weight"],
                c["qk_weight"],
                c["output_norm_weight"],
                c["n"],
                c["block_write_idx"],
                c["eps"],
                c["output_norm_eps"],
                quant_dtype=c["quant_dtype"],
                store_prefix=c["store_prefix"],
                schedule=sched,
                call_idx=i,
                backend=args.backend,
            )

    return bencher.bench(_run)


def bench_attn_res_fn(N, D, L, layout, metric, args):
    if args.op == "inplace":
        return _bench_inplace_forward(N, args)
    dtype = arg_to_torch_dtype[args.dtype]
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )
    elem_size = torch.tensor([], dtype=dtype, device="cuda").element_size()
    # Minimum required traffic: every candidate read once + output written once.
    mem = (N * L * D + N * D) * elem_size

    if args.op == "standalone":
        mem += 2 * N * D * elem_size
        bencher.build_pool(
            [functools.partial(generate_attn_res_standalone_inputs, N)],
            [["prefix", "delta", "blocks", "nw", "qkw", "onw"]],
        )

        def _run(prefix, delta, blocks, nw, qkw, onw):
            return attn_res_inplace(
                prefix,
                delta,
                blocks,
                nw,
                qkw,
                onw,
                L - 1,
                -1,
                args.eps,
                args.out_eps,
                backend=args.backend,
            )

        ms = bencher.bench(_run)
    elif args.op == "gate":
        # L counts the prefix, so the packed block holds L - 1 rows.
        with_add = args.add_hidden or args.add_hidden2
        if args.add_hidden:
            mem += 2 * N * D * elem_size  # add_hidden read + prefix write-back
        if args.add_hidden2:
            mem += N * D * elem_size  # second addend read
        if args.close_block:
            mem += N * L * D * elem_size  # fused block_out write, no separate cat

        _p_gen = functools.partial(
            _generate_attn_res_gate_pool_inputs,
            N,
            D,
            L - 1,
            dtype,
            with_add,
            args.add_hidden2,
            args.onorm,
        )
        _out_val_keys = [
            "prefix",
            "block_residual",
            "score_weight",
            "add_hidden",
            "add_hidden2",
            "output_rms_weight",
        ]
        bencher.build_pool([_p_gen], [_out_val_keys])

        def _run(
            prefix,
            block_residual,
            score_weight,
            add_hidden,
            add_hidden2,
            output_rms_weight,
        ):
            attn_res_gate(
                prefix,
                block_residual,
                score_weight,
                args.eps,
                add_hidden,
                add_hidden2,
                output_rms_weight=output_rms_weight,
                output_rms_eps=args.out_eps,
                scale=args.scale,
                close_block=args.close_block,
                backend=args.backend,
            )

        ms = bencher.bench(_run)
    else:
        _p_gen = functools.partial(
            _generate_attn_res_fwd_pool_inputs, N, D, L, dtype, args.onorm, layout
        )
        _out_val_keys = ["query", "residuals", "rms_weight", "output_rms_weight"]
        bencher.build_pool([_p_gen], [_out_val_keys])

        def _run(query, residuals, rms_weight, output_rms_weight):
            attn_res_fwd(
                query,
                residuals,
                rms_weight,
                output_rms_weight,
                args.eps,
                args.scale,
                layout=layout,
                backend=args.backend,
            )

        ms = bencher.bench(_run)

    if metric == "time":
        return ms
    if metric == "bandwidth":
        return mem / (ms * 1e-3) * 1e-9
    raise ValueError("Unknown metric: " + metric)


def run_benchmark(args):
    if args.op == "gate":
        layouts = ("packed",)  # the gate is packed-only
    elif args.op == "standalone":
        layouts = ("standalone",)
    elif args.op == "inplace":
        layouts = ("forward",)
    else:
        layouts = _LAYOUTS if args.layout == "all" else (args.layout,)
    metrics = ("time", "bandwidth") if args.metric == "all" else (args.metric,)
    if args.op == "inplace":
        metrics = ("time",)
    line_vals = [f"{layout}_{metric}" for metric in metrics for layout in layouts]

    benchmark = triton.testing.Benchmark(
        x_names=["N", "D", "L"],
        x_vals=get_benchmark_shapes(args),
        line_arg="provider",
        line_vals=line_vals,
        line_names=line_vals,
        styles=[("red", "-"), ("blue", "-"), ("green", "-"), ("yellow", "-")][
            : len(line_vals)
        ],
        ylabel="",
        plot_name=get_caller_name_no_ext()
        + f"_{args.op}_{args.dtype}"
        + ("" if args.backend == "triton" else f"_{args.backend}")
        + ("_prepared" if args.prepare else ""),
        args={},
    )

    @triton.testing.perf_report([benchmark])
    def bench_fn(N, D, L, provider):
        layout, metric = provider.rsplit("_", 1)
        return bench_attn_res_fn(N, D, L, layout, metric, args)

    bench_fn.run(save_path="." if args.o else None, print_data=True)


def parse_args():
    parser = get_parser(kernel_name="attention-residual")
    parser.add_argument("-N", type=int, default=None, help="Number of tokens")
    parser.add_argument("-D", type=int, default=None, help="Hidden size")
    parser.add_argument("-L", type=int, default=None, help="Residual candidates")
    parser.add_argument(
        "--op",
        type=str,
        default="fwd",
        choices=["fwd", "gate", "inplace", "standalone"],
        help=(
            "attn_res_fwd (both layouts), attn_res_gate (packed, inference), "
            "inplace (a 187-call forward, ms per forward), or standalone (one dense BF16 call)"
        ),
    )
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Reuse the fixed-size schedule for --op inplace --backend gluon",
    )
    parser.add_argument(
        "--add-hidden",
        dest="add_hidden",
        action="store_true",
        default=False,
        help="For --op gate: fold the prefix += hidden add into the kernel",
    )
    parser.add_argument(
        "--add-hidden2",
        dest="add_hidden2",
        action="store_true",
        default=False,
        help="For --op gate: also fold a second addend (implies --add-hidden)",
    )
    parser.add_argument(
        "--close-block",
        dest="close_block",
        action="store_true",
        default=False,
        help=(
            "For --op gate: also fuse cat([block_residual, prefix_out], -2) into "
            "the kernel, instead of a separate torch.cat"
        ),
    )
    parser.add_argument(
        "--sweep",
        type=str,
        default="prefill",
        choices=["prefill", "decode", "all"],
        help="Token counts to sweep: prefill sizes, the decode range (1-128), or both",
    )
    parser.add_argument(
        "--layout",
        type=str,
        default="all",
        choices=[*_LAYOUTS, "all"],
        help="Residual layout: sequence (2-pass), packed (1-pass), or all",
    )
    parser.add_argument(
        "--dtype", type=str, default="bf16", choices=list(arg_to_torch_dtype)
    )

    override_parser_action(
        parser, action="--metric", choices=["all", "time", "bandwidth"], default="all"
    )

    parser.add_argument(
        "--onorm", action="store_true", default=False, help="Enable the output RMSNorm"
    )
    parser.add_argument("--eps", type=float, default=1e-6, help="RMSNorm epsilon")
    parser.add_argument(
        "--out-eps",
        type=float,
        default=1e-6,
        help="For --op gate: output RMSNorm epsilon (independent of --eps)",
    )
    parser.add_argument("--scale", type=float, default=1.0, help="Logit scale")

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
    # --backend auto: the gfx1250 Gluon kernels where they exist, else Triton
    args.backend = args.backend or ("gluon" if get_arch() == "gfx1250" else "triton")
    if args.op == "standalone" and (
        args.dtype != "bf16"
        or args.D not in (None, 7168)
        or (args.L is not None and not 2 <= args.L <= 9)
        or (args.N is not None and args.N < 1)
    ):
        raise ValueError("standalone requires BF16, D=7168, N >= 1 and 2 <= L <= 9")
    if args.prepare and (args.op != "inplace" or args.backend != "gluon"):
        raise ValueError("--prepare requires --op inplace --backend gluon")
    if args.print_vgpr:
        print("Retrieving VGPR usage for attn_res Triton kernels...")
        print_vgpr(lambda: run_benchmark(args), get_caller_name_no_ext())
        return 0
    run_benchmark(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
