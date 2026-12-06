# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Benchmark the Mamba2 selective_state_update decode op.

The op is bound by the fp32 state, which it reads and writes once. The
bandwidth metric uses the bytes that one launch moves.

The state pool has --slots slots and does not rotate. The other inputs rotate.
The slot indices are random, so state loads are scattered, as in serving.
"""

import functools

import torch
import triton

from aiter.ops.triton.mamba.selective_state_update import selective_state_update
from op_tests.op_benchmarks.triton.utils.argparse import (
    get_do_bench_graph_kwargs,
    get_parser,
    get_rot_bufs_kwargs,
    override_parser_action,
)
from op_tests.op_benchmarks.triton.utils.benchmark_utils import (
    get_caller_name_no_ext,
)
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)
from op_tests.triton_tests.mamba.test_selective_state_update import (
    make_inputs,
    make_state,
)

_ROT_KEYS = [
    "x",
    "dt",
    "A",
    "B",
    "C",
    "D",
    "dt_bias",
    "z",
    "state_batch_indices",
    "out",
]


def _rot_inputs(batch, nheads, headdim, dstate, ngroups, slots):
    inp = make_inputs(batch, nheads, headdim, dstate, ngroups, slots)
    out = torch.empty(inp[0].shape, dtype=inp[0].dtype, device="cuda")
    return (*inp, out)


def bytes_moved(batch, nheads, headdim, dstate, ngroups):
    """Compulsory traffic for one launch: fp32 state, bf16 activations."""
    total = 2 * batch * nheads * headdim * dstate * 4  # state read + write
    total += 3 * batch * nheads * headdim * 2  # x, z, out
    total += 2 * batch * ngroups * dstate * 2  # B, C
    total += batch * nheads * 2 + 2 * nheads * 4  # dt, then tied A and dt_bias
    total += nheads * headdim * 4 + batch * 4  # D, state_batch_indices
    return total


def run_benchmark(args):
    if args.metric == "time":
        ylabel = "Time_(ms)"
    elif args.metric == "bandwidth":
        ylabel = "Bandwidth_(GB/s)"
    else:
        raise NotImplementedError(f"{args.metric} is not supported")

    benchmark = triton.testing.Benchmark(
        x_names=["batch"],
        x_vals=[int(b) for b in args.batch.split(",")],
        line_arg="unit",
        line_vals=[ylabel],
        line_names=[""],  # prevents doubled bandwidth text
        styles=[("green", "-")],
        ylabel=ylabel,
        plot_name=get_caller_name_no_ext(),
        args={"metric": args.metric},
    )
    shape = (args.nheads, args.headdim, args.dstate, args.ngroups)
    config = None
    if args.block_size_m is not None:
        config = {"BLOCK_SIZE_M": args.block_size_m, "num_warps": args.num_warps}
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )

    @triton.testing.perf_report([benchmark])
    def bench_selective_state_update(batch, metric, **kwargs):
        slots = max(args.slots, batch + 1)
        bencher.build_pool(
            [functools.partial(_rot_inputs, batch, *shape, slots)],
            [_ROT_KEYS],
            inp_gen_fixed_fns=[lambda: (make_state(slots, *shape[:3]),)],
            inp_fixed_keys=[["state"]],
        )
        ms = bencher.bench(
            functools.partial(selective_state_update, dt_softplus=True, config=config)
        )
        if metric == "time":
            return ms
        return bytes_moved(batch, *shape) / (ms * 1e-3) * 1e-9  # GB/s

    bench_selective_state_update.run(save_path="." if args.o else None, print_data=True)


def parse_args(args: list[str] | None = None):
    parser = get_parser(kernel_name="Mamba2 selective_state_update")
    override_parser_action(
        parser, action="--metric", choices=["time", "bandwidth"], default="bandwidth"
    )
    parser.add_argument("--batch", default="1,2,4,8,16,32,64,128,256")
    # Defaults are the Nemotron 3 Super Mamba2 layer.
    parser.add_argument("--nheads", type=int, default=128)
    parser.add_argument("--headdim", type=int, default=64)
    parser.add_argument("--dstate", type=int, default=128)
    parser.add_argument("--ngroups", type=int, default=8)
    parser.add_argument("--slots", type=int, default=256)
    # Set both to measure one launch config instead of DEFAULT.json.
    parser.add_argument("--block-size-m", type=int, default=None)
    parser.add_argument("--num-warps", type=int, default=4)
    parser.add_argument(
        "-o", action="store_true", help="Write performance results to CSV file"
    )
    return parser.parse_args(args=args)


def main(args: list[str] | None = None) -> None:
    run_benchmark(parse_args(args=args))


if __name__ == "__main__":
    main()
