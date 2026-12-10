# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""TritonAllReduce on 2, 4 or 8 gfx950 GPUs vs RCCL and aiter's custom all-reduce (CAR),
and its fp8 all-gather mode (--fp8, compares with CAR's open_fp8_quant on fp16 input).
The time is the slowest rank, in a HIP graph, over a rotating pool of inputs."""

import multiprocessing as mp

import torch
import torch.distributed as dist
import triton

import aiter
from aiter import logger
from aiter.dist.parallel_state import get_tp_group
from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port
from aiter.ops.triton.comms.triton_ar import TritonAllReduce
from aiter.ops.triton.utils._triton import arch_info
from aiter.test_common import ensure_spawn_method
from op_tests.op_benchmarks.triton.utils.argparse import (
    get_do_bench_graph_kwargs,
    get_parser,
    get_rot_bufs_kwargs,
    override_parser_action,
)
from op_tests.op_benchmarks.triton.utils.benchmark_utils import get_caller_name_no_ext
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)

SIZES_KB = [8, 64, 256, 1024, 4096, 16384, 65536]


def benchmark(args, rank, device, tp, ar):
    dtype = torch.float16 if args.fp8 else torch.bfloat16
    ca = tp.device_communicator.ca_comm
    fns = {
        "triton": lambda x, out: ar(x, out, fp8=args.fp8),
        "rccl": lambda x, out: dist.all_reduce(x, group=tp.device_group),
    }
    if ca is not None and not ca.disabled:
        fns["car"] = lambda x, out: ca.all_reduce(
            x, out=out, registered_input=False, open_fp8_quant=args.fp8
        )
    unit = "us" if args.metric == "time" else "GB/s"
    config = triton.testing.Benchmark(
        x_names=["kb"],
        x_vals=args.kb,
        line_arg="provider",
        line_vals=list(fns),
        line_names=list(fns),
        ylabel=unit,
        plot_name=get_caller_name_no_ext(),
        args={},
    )
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )

    @triton.testing.perf_report([config])
    def _run(kb, provider):
        numel = kb * 1024 // 2

        def gen():
            x = torch.randn(numel, dtype=torch.float32, device=device).to(dtype)
            return x, torch.empty_like(x)

        bencher.build_pool([gen], [["x", "out"]])
        ms = bencher.bench_synced(fns[provider], dist_group=tp.cpu_group)
        per_rank = [None] * args.world_size
        dist.all_gather_object(per_rank, ms, group=tp.cpu_group)
        ms = max(per_rank)
        if args.metric == "time":
            return ms * 1e3
        return numel * 2 * 1e-9 / (ms * 1e-3)

    write_csv = args.o and rank == 0
    _run.run(save_path="." if write_csv else None, print_data=rank == 0)


def _worker(rank, init_method, args):
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    aiter.init_dist_env(args.world_size, rank, distributed_init_method=init_method)
    tp = get_tp_group()
    ar = None
    try:
        ar = TritonAllReduce(tp.cpu_group, max_bytes=max(args.kb) * 1024, fp8=args.fp8)
        benchmark(args, rank, device, tp, ar)
        assert ar.error() == [0, 0, 0, 0], f"a wait timed out: {ar.error()}"
    finally:
        if ar is not None:
            ar.close()
        aiter.destroy_dist_env()


def parse_args():
    parser = get_parser(kernel_name="all-reduce")
    parser.add_argument(
        "--kb",
        type=int,
        nargs="+",
        default=SIZES_KB,
        help="message sizes in KB",
    )
    parser.add_argument(
        "--world-size", type=int, default=4, choices=[2, 4, 8], help="ranks"
    )
    parser.add_argument(
        "--fp8",
        action="store_true",
        default=False,
        help="fp16 input, fp8 all-gather (triton fp8=True; CAR open_fp8_quant)",
    )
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
        logger.warning("bench_triton_ar needs %d gfx950 GPUs: skipped", args.world_size)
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
