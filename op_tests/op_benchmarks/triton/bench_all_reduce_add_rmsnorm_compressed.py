# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Triton all-reduce + residual add + RMSNorm with the fp8-compressed all-gather
(TlLamport2QRMSNorm) vs the exact op (TlLamport2RMSNorm) on 4 or 8 gfx950 GPUs (on 2
both run the exact path), bf16 or static-scale fp8 output. The time is the slowest rank, in a
HIP graph. The compressed op runs with Q_MIN_ROWS = 1, so every two-shot row count
(> 4 rows) is compressed: the crossover with "exact" is the Q_MIN_ROWS to tune.
``--sweep Q_MIN_ROWS=512,1024`` times each config value instead."""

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
from aiter.ops.triton.comms.fused.all_reduce_add_rmsnorm_compressed import (
    TlLamport2QRMSNorm,
)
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

TOKENS = [256, 512, 1024, 2048, 4096, 8192]
EPS, SCALE = 1e-6, 0.05


def benchmark(args, device, tp, comms):
    config = triton.testing.Benchmark(
        x_names=["tokens"],
        x_vals=args.tokens,
        line_arg="provider",
        line_vals=list(comms),
        line_names=list(comms),
        ylabel="us",
        plot_name=get_caller_name_no_ext(),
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
    """The exact op, then a compressed op for each config of --sweep (default: the
    tuned WS_BLK with Q_MIN_ROWS = 1). The constructors and register() are collective. A
    config that the constructor rejects is skipped on all ranks."""
    comms = {}
    rank = dist.get_rank(tp.cpu_group)
    exact = TlLamport2RMSNorm(rank, args.world_size, args.hidden, max(args.tokens))
    exact.register(tp.cpu_group)
    comms["exact"] = exact
    base = {"WS_BLK": exact.ws_blk, "Q_MIN_ROWS": 1}
    for name, config in get_sweep_configs(args, default="compressed").items():
        config = {**base, **(config or {})}
        try:
            op = TlLamport2QRMSNorm(
                rank, args.world_size, args.hidden, max(args.tokens), config=config
            )
        except AssertionError as err:
            if rank == 0:
                logger.warning("config %s skipped: %s", name, err)
            continue
        op.register(tp.cpu_group)
        comms[name] = op
    return comms


def parse_args():
    parser = get_parser(
        kernel_name="All-reduce (fp8 all-gather) + residual add + RMSNorm"
    )
    parser.add_argument(
        "--tokens", type=int, nargs="+", default=TOKENS, help="token counts"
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
    add_sweep_argument(parser)
    parser.add_argument(
        "-o", action="store_true", default=False, help="Write results to CSV"
    )
    override_parser_action(parser, action="--metric", choices=["time"], default="time")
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
