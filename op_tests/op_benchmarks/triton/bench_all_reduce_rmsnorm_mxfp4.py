# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Gluon all-reduce + residual add + RMSNorm + MXFP4 quant on 2, 4 or 8 gfx950 GPUs.
The time is the slowest rank, in a HIP graph. ``--sweep KEY=V1,V2`` times each
combination of config values: the tuning scripts cannot time a kernel that all ranks
must launch together. ``--compare-mxfp8`` also times fused_all_reduce_rmsnorm_mxfp8 on
the same inputs, if its comm accepts the shape."""

import itertools
import multiprocessing as mp

import torch
import torch.distributed as dist
import triton

import aiter
from aiter import logger
from aiter.dist.parallel_state import get_tp_group
from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port
from aiter.ops.triton.comms.fused.all_reduce_rmsnorm_mxfp4 import (
    AllReduceRmsnormMxfp4,
    fused_all_reduce_rmsnorm_mxfp4,
)
from aiter.ops.triton.comms.fused.all_reduce_rmsnorm_mxfp8 import (
    AllReduceRmsnormMxfp8,
    fused_all_reduce_rmsnorm_mxfp8,
)
from aiter.ops.triton.utils._triton import arch_info
from aiter.test_common import ensure_spawn_method
from aiter.utility import dtypes
from op_tests.multigpu_tests.triton_test.test_all_reduce_rmsnorm_mxfp4 import (
    generate_all_reduce_rmsnorm_mxfp4_inputs,
)
from op_tests.op_benchmarks.triton.utils.argparse import (
    add_sweep_argument,
    get_do_bench_graph_kwargs,
    get_parser,
    get_rot_bufs_kwargs,
    get_sweep_configs,
    override_parser_action,
)
from op_tests.op_benchmarks.triton.utils.benchmark_utils import get_caller_name_no_ext
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)

TOKENS = [1, 2, 4, 8, 16, 32, 64, 128]


def _outputs(provider, tokens, hidden, device):
    """The output buffers of the op of provider."""
    if provider == "mxfp8":
        x_q = torch.empty((tokens, hidden), dtype=torch.float8_e4m3fn, device=device)
        x_s = torch.empty((tokens, hidden // 32), dtype=torch.uint8, device=device)
    else:
        x_q = torch.empty((tokens, hidden // 2), dtype=dtypes.fp4x2, device=device)
        rows, cols = tokens, hidden // 32
        if tokens >= 32:  # the shuffled scale layout
            rows, cols = (tokens + 255) // 256 * 256, (cols + 7) // 8 * 8
        x_s = torch.empty((rows, cols), dtype=torch.uint8, device=device)
    res_out = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    return x_q, x_s, res_out


def benchmark(args, device, tp, comms):
    unit = "us" if args.metric == "time" else "GB/s"
    config = triton.testing.Benchmark(
        x_names=["tokens"],
        x_vals=args.tokens,
        line_arg="provider",
        line_vals=list(comms),
        line_names=list(comms),
        ylabel=unit,
        plot_name=get_caller_name_no_ext(),
        args={},
    )
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )
    rank = dist.get_rank(tp.cpu_group)
    seeds = itertools.count()

    @triton.testing.perf_report([config])
    def _run(tokens, provider):
        weight = generate_all_reduce_rmsnorm_mxfp4_inputs(
            tokens, args.hidden, args.gemma, 0, rank, device
        )[2]

        def gen_rot():
            x, residual, _ = generate_all_reduce_rmsnorm_mxfp4_inputs(
                tokens, args.hidden, args.gemma, next(seeds), rank, device
            )
            return (x, residual) + _outputs(provider, tokens, args.hidden, device)

        bencher.build_pool(
            [gen_rot],
            [["x", "residual", "x_q", "x_s", "res_out"]],
            [lambda: (weight,)],
            [["weight"]],
        )

        def fn(x, residual, x_q, x_s, res_out, weight):
            op = (
                fused_all_reduce_rmsnorm_mxfp8
                if provider == "mxfp8"
                else fused_all_reduce_rmsnorm_mxfp4
            )
            return op(
                x,
                residual,
                weight,
                1e-6,
                comms[provider],
                gemma=args.gemma,
                out=(x_q, x_s, res_out),
            )

        ms = bencher.bench_synced(fn, dist_group=tp.cpu_group)
        per_rank = [None] * args.world_size
        dist.all_gather_object(per_rank, ms, group=tp.cpu_group)
        ms = max(per_rank)
        if args.metric == "time":
            return ms * 1e3
        return tokens * args.hidden * 2 * 1e-9 / (ms * 1e-3)

    write_csv = args.o and rank == 0
    _run.run(save_path="." if write_csv else None, print_data=rank == 0)


def _worker(rank, init_method, args):
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    aiter.init_dist_env(args.world_size, rank, distributed_init_method=init_method)
    tp = get_tp_group()
    comms = {}
    try:
        comms = _comms(args, tp)
        benchmark(args, device, tp, comms)
        for comm in comms.values():
            assert comm.error() == [0, 0, 0, 0], "a wait timed out"
    finally:
        for comm in comms.values():
            comm.close()
        aiter.destroy_dist_env()


def _comms(args, tp):
    """An MXFP4 comm for each config of --sweep, or for the tuned config, and the MXFP8
    comm with its tuned config for --compare-mxfp8. The constructors are collective. A
    comm that the constructor rejects is skipped on all ranks."""
    kinds = {
        name: (AllReduceRmsnormMxfp4, config)
        for name, config in get_sweep_configs(args, default="mxfp4").items()
    }
    if args.compare_mxfp8:
        kinds["mxfp8"] = (AllReduceRmsnormMxfp8, None)
    comms = {}
    for name, (kind, config) in kinds.items():
        try:
            comms[name] = kind(
                tp.cpu_group, max(args.tokens), args.hidden, config=config
            )
        except AssertionError as err:
            if dist.get_rank(tp.cpu_group) == 0:
                logger.warning("%s skipped: %s", name, err)
    return comms


def parse_args():
    parser = get_parser(kernel_name="All-reduce + RMSNorm + MXFP4 quant")
    parser.add_argument(
        "--tokens", type=int, nargs="+", default=TOKENS, help="token counts"
    )
    parser.add_argument(
        "--world-size", type=int, default=8, choices=[2, 4, 8], help="ranks"
    )
    parser.add_argument("--hidden", type=int, default=16384, help="hidden size")
    parser.add_argument(
        "--gemma", action="store_true", default=False, help="Gemma norm (1 + weight)"
    )
    parser.add_argument(
        "--compare-mxfp8",
        action="store_true",
        default=False,
        help="also time fused_all_reduce_rmsnorm_mxfp8 on the same inputs",
    )
    add_sweep_argument(parser)
    parser.add_argument(
        "-o", action="store_true", default=False, help="Write results to CSV"
    )
    override_parser_action(
        parser, action="--metric", choices=["time", "bandwidth"], default="time"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if torch.cuda.device_count() < args.world_size or arch_info.get_arch() != "gfx950":
        logger.warning("bench needs %d gfx950 GPUs: skipped", args.world_size)
        return
    ensure_spawn_method()
    init_method = get_distributed_init_method(get_ip(), get_open_port())
    with mp.Pool(processes=args.world_size) as pool:
        results = [
            pool.apply_async(_worker, (rank, init_method, args))
            for rank in range(args.world_size)
        ]
        for result in results:
            result.get(timeout=1800)


if __name__ == "__main__":
    main()
