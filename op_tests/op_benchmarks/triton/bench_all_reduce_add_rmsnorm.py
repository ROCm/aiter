# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Benchmark all-reduce + residual add + RMSNorm on 2, 4 or 8 gfx950 GPUs.

Use --fp8-all-gather to compare the tuned FP8 gather with the exact baseline.
"""

import itertools
import multiprocessing as mp

import torch
import torch.distributed as dist
import triton

import aiter
from aiter import logger
from aiter.dist.parallel_state import get_tp_group
from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port
from aiter.ops.triton.comms.fused.all_reduce_add_rmsnorm import TlLamport2RMSNorm
from aiter.ops.triton.utils._triton import arch_info
from aiter.test_common import ensure_spawn_method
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

TOKENS = [1, 4, 16, 64, 128, 256, 512, 1024, 2048]
FP8_GATHER_TOKENS = [256, 512, 1024, 2048, 4096, 8192]
EPS, SCALE = 1e-6, 0.05


def benchmark(args, device, tp, comms):
    config = triton.testing.Benchmark(
        x_names=["tokens"],
        x_vals=args.tokens,
        line_arg="provider",
        line_vals=list(comms),
        line_names=list(comms),
        ylabel="us",
        plot_name=get_caller_name_no_ext()
        + ("_compressed" if args.fp8_all_gather else ""),
        args={},
    )
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )
    rank = dist.get_rank(tp.cpu_group)
    seeds = itertools.count()
    weight = (
        torch.rand(
            args.hidden,
            generator=torch.Generator(device=device).manual_seed(5),
            dtype=torch.float32,
            device=device,
        )
        + 0.5
    ).to(torch.bfloat16)
    scale = torch.tensor([SCALE], dtype=torch.float32, device=device)

    @triton.testing.perf_report([config])
    def _run(tokens, provider):
        def gen_rot():
            g = torch.Generator(device=device).manual_seed(1000 * next(seeds) + rank)
            x = torch.randn(
                tokens, args.hidden, generator=g, dtype=torch.bfloat16, device=device
            )
            # the residual is the same on every rank, as the op requires
            g = torch.Generator(device=device).manual_seed(tokens)
            residual = torch.randn(
                tokens, args.hidden, generator=g, dtype=torch.bfloat16, device=device
            )
            return x, residual

        bencher.build_pool(
            [gen_rot],
            [["x", "residual"]],
            [lambda: (weight, scale)],
            [["weight", "scale"]],
        )

        def fn(x, residual, weight, scale):
            return comms[provider](
                x, residual, weight, EPS, scale if args.fp8 else None
            )

        ms = bencher.bench_synced(fn, dist_group=tp.cpu_group)
        per_rank = [None] * args.world_size
        dist.all_gather_object(per_rank, ms, group=tp.cpu_group)
        return max(per_rank) * 1e3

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
    finally:
        for comm in comms.values():
            comm.close()
        aiter.destroy_dist_env()


def _comms(args, tp):
    """Register the tuned op or sweep candidates, with an exact baseline for FP8 gather."""
    comms = {}
    rank = dist.get_rank(tp.cpu_group)
    shape = (rank, args.world_size, args.hidden, max(args.tokens))
    if args.fp8_all_gather:
        exact = TlLamport2RMSNorm(*shape)
        exact.register(tp.cpu_group)
        comms["exact"] = exact
    default = "compressed" if args.fp8_all_gather else "triton"
    for name, config in get_sweep_configs(args, default=default).items():
        try:
            op = TlLamport2RMSNorm(
                *shape, config=config, fp8_all_gather=args.fp8_all_gather
            )
        except AssertionError as err:
            if rank == 0:
                logger.warning("config %s skipped: %s", name, err)
            continue
        op.register(tp.cpu_group)
        comms[name] = op
    return comms


def parse_args():
    parser = get_parser(kernel_name="All-reduce + residual add + RMSNorm")
    parser.add_argument(
        "--tokens", type=int, nargs="+", help="token counts for all providers"
    )
    parser.add_argument(
        "--world-size", type=int, default=4, choices=[2, 4, 8], help="ranks"
    )
    parser.add_argument(
        "--hidden", type=int, default=8192, help="hidden size (power of 2)"
    )
    parser.add_argument(
        "--fp8",
        action="store_true",
        default=False,
        help="static per-tensor fp8 output",
    )
    parser.add_argument(
        "--fp8-all-gather",
        action="store_true",
        help="Compare exact and FP8 all-gather independently of --fp8 output. "
        "Sweeping Q_MIN_ROWS or SUB enables this comparison. "
        "Use --sweep Q_MIN_ROWS=1 to measure the crossover.",
    )
    add_sweep_argument(parser)
    parser.add_argument(
        "-o", action="store_true", default=False, help="Write results to CSV"
    )
    override_parser_action(parser, action="--metric", choices=["time"], default="time")
    args = parser.parse_args()
    if any(item.startswith(("Q_MIN_ROWS=", "SUB=")) for item in args.sweep or ()):
        args.fp8_all_gather = True
    if args.tokens is None:
        args.tokens = FP8_GATHER_TOKENS if args.fp8_all_gather else TOKENS
    return args


def main():
    args = parse_args()
    if torch.cuda.device_count() < args.world_size or arch_info.get_arch() != "gfx950":
        logger.warning("bench needs %d gfx950 GPUs: skipped", args.world_size)
        return
    if args.fp8_all_gather and args.world_size == 2:
        logger.warning(
            "FP8 all-gather requires 4 or 8 GPUs. Both paths use exact mode."
        )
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
