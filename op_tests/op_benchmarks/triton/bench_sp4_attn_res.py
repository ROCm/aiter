# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Single-device SP4 kernel timings with local peer buffers, excluding link latency."""

import triton

from aiter.ops.triton.fusions.sp4_attn_res import sp4_attn_res, sp4_reduce_local
from aiter.ops.triton.utils._triton.arch_info import get_arch
from op_tests.op_benchmarks.triton.utils.argparse import (
    get_do_bench_graph_kwargs,
    get_parser,
    get_rot_bufs_kwargs,
)
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)
from op_tests.triton_tests.fusions.test_sp4_attn_res import generate_sp4_inputs


def main():
    parser = get_parser(kernel_name="sp4-attn-res")
    parser.add_argument("-N", type=int, default=8192, help="Full prefill token count")
    parser.add_argument("--rank", type=int, default=3, choices=range(4))
    args = parser.parse_args()
    if get_arch() != "gfx1250" or not 6912 <= args.N <= 8192:
        parser.error("requires gfx1250 and 6912 to 8192 tokens")
    bench = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )
    bench.build_pool(
        [lambda: generate_sp4_inputs(args.N, args.rank)],
        [["prefix", "bank", "weights", "x", "peers", "ex"]],
    )
    report = triton.testing.Benchmark(
        x_names=["depth"],
        x_vals=list(range(2, 9)),
        line_arg="mode",
        line_vals=["split", "fused"],
        line_names=["split (local peers)", "fused (local peers)"],
        styles=[("red", "-"), ("blue", "-")],
        ylabel="us",
        plot_name=f"sp4_attn_res_local_N{args.N}_rank{args.rank}",
        args={},
    )

    @triton.testing.perf_report([report])
    def measure(depth, mode):
        def run(prefix, bank, weights, x, peers, ex):
            partial = x if mode == "fused" else None
            delta = None if partial is not None else sp4_reduce_local(x, ex)
            return sp4_attn_res(
                prefix,
                bank,
                *weights,
                depth,
                1e-5,
                1e-5,
                exchange=ex,
                tokens=args.N,
                partial=partial,
                delta=delta,
            )

        return bench.bench(run) * 1000

    measure.run(print_data=True, save_path="." if args.o else None)


if __name__ == "__main__":
    main()
