# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""
TlLamport2RMSNorm (aiter/ops/triton/comms/fused/all_reduce_add_rmsnorm.py): fused all-reduce +
residual add + RMSNorm, bf16 and static-scale fp8 output. One-shot and
two-shot row counts (also uneven parts), calls that alternate the two modes
back to back, and a HIP graph replayed with new data. All ranks must get the
same bits. Also checks that TL2_CHECK_REPLICATED=1 rejects a residual that
differs between ranks (the op requires a replicated residual). Runs on 2, 4
and 8 gfx950 GPUs, and with a 2-rank group on devices 2-3 (group rank != device).

Arguments (script; pytest runs every case of CASES):
  default  one case: the largest world size of 2 / 4 / 8 that fits (8 with 8
           GPUs), the first row list (one-shot and two-shot rows), bf16 and fp8
           output: one process group (what CI runs).
  --full   every case of CASES that fits: both row lists at 2, 4 and 8 GPUs and
           the 2-rank group on devices 2-3.
  -t given explicitly overrides the world sizes.

    python3 op_tests/multigpu_tests/triton_test/test_all_reduce_add_rmsnorm.py
    python3 -m pytest -q op_tests/multigpu_tests/triton_test/test_all_reduce_add_rmsnorm.py
"""

import argparse
import multiprocessing as mp
import os

import pytest
import torch
import torch.distributed as dist

from aiter import logger
from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port
from aiter.ops.triton.utils._triton import arch_info
from aiter.test_common import (
    add_multigpu_args,
    ensure_spawn_method,
    resolve_multigpu_args,
)

H, EPS, SCALE = 8192, 1e-6, 0.05
# Row counts: one-shot is <= 4 rows by default. The second list has odd counts
# and 1027 rows, where values that cancel make the order of the fp32 sum show.
ROW_LISTS = [
    [1, 3, 4, 5, 16, 64, 100, 1, 128, 4, 256, 1027, 2],
    [1, 2, 3, 4, 5, 8, 17, 31, 64, 127, 513, 1027, 2048, 3],
]
# (GPUs, row list, device offset): offset 2 puts group ranks 0-1 on devices 2-3
CASES = [(w, i, 0) for w in (2, 4, 8) for i in range(len(ROW_LISTS))] + [(2, 0, 2)]

SKIP = arch_info.get_arch() != "gfx950"
pytestmark = pytest.mark.skipif(SKIP, reason="needs gfx950 GPUs")


def _worker(rank, world, init_method, rows_list, offset):
    from aiter.ops.triton.comms.fused.all_reduce_add_rmsnorm import TlLamport2RMSNorm

    torch.cuda.set_device(rank + offset)
    dev = torch.device("cuda", rank + offset)
    dist.init_process_group(
        "gloo", init_method=init_method, rank=rank, world_size=world
    )
    try:
        op = TlLamport2RMSNorm(
            rank, world, H, max(rows_list)
        )  # device: the current one
        op.register(dist.group.WORLD)
        w = (
            torch.rand(
                H,
                generator=torch.Generator(device=dev).manual_seed(5),
                dtype=torch.float32,
                device=dev,
            )
            + 0.5
        ).to(torch.bfloat16)
        sc = torch.tensor([SCALE], dtype=torch.float32, device=dev)
        failures = []

        def inputs(rows, seed):
            g = torch.Generator(device=dev).manual_seed(seed)
            xs = [
                torch.randn(rows, H, generator=g, dtype=torch.bfloat16, device=dev)
                for _ in range(world)
            ]
            # the same on every rank (same seed): the op requires a replicated
            # residual, as in tensor parallelism
            res = torch.randn(rows, H, generator=g, dtype=torch.bfloat16, device=dev)
            s = sum(t.float() for t in xs)
            mag = sum(t.float().abs() for t in xs) + res.float().abs()
            return xs[rank], res, (s + res.float()).to(torch.bfloat16), mag

        def bad(out, res_out, v, mag, quant):
            # residual_out: the kernel adds the ranks as a tree ((x0+x2)+(x1+x3)
            # at 4 GPUs), not in rank order. Where values cancel, fp32 rounding
            # in either order is amplified (1027 rows: 8 bf16 ulp at 1.8e-6).
            # Allow 1 ulp or the fp32 bound 4 * 2^-24 * (sum |x_i| + |res|).
            dr = (res_out.view(torch.int16).int() - v.view(torch.int16).int()).abs()
            n = int(
                (
                    (dr > 1)
                    & ((res_out.float() - v.float()).abs() > 4 * 2.0**-24 * mag)
                ).sum()
            )
            # out: the norm of the kernel's own residual_out, so this check does
            # not inherit the all-reduce's order of summation
            vf = res_out.float()
            y = vf * torch.rsqrt(vf.pow(2).mean(-1, keepdim=True) + EPS) * w.float()
            if quant:
                q = (y / SCALE).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                a, b = out.view(torch.uint8).int(), q.view(torch.uint8).int()
                same = (a >> 7) == (b >> 7)
                steps = torch.where(
                    same, ((a & 0x7F) - (b & 0x7F)).abs(), (a & 0x7F) + (b & 0x7F)
                )
                return n + int((steps > 1).sum())
            d = (
                out.view(torch.int16).int()
                - y.to(torch.bfloat16).view(torch.int16).int()
            ).abs()
            return n + int((d > 1).sum())

        def ranks_differ(out, res_out):
            mine = torch.cat(
                [
                    out.view(torch.uint8).flatten().int(),
                    res_out.view(torch.uint8).flatten().int(),
                ]
            ).cpu()
            parts = [torch.empty_like(mine) for _ in range(world)]
            dist.all_gather(parts, mine)  # gloo: CPU tensors
            return not all(torch.equal(parts[0], p) for p in parts)

        def check(tag, rows, o, v, mag, quant):
            if bad(*o, v, mag, quant):
                failures.append(
                    f"rank {rank} {tag} rows {rows} mode {op.mode(rows)}: wrong values"
                )
            if ranks_differ(*o):
                failures.append(
                    f"rank {rank} {tag} rows {rows} mode {op.mode(rows)}: ranks differ"
                )

        for quant in (False, True):
            s_arg = sc if quant else None
            tag = "fp8" if quant else "bf16"
            cases = [inputs(r, i) for i, r in enumerate(rows_list)]
            outs = [
                tuple(t.clone() for t in op(x, r, w, EPS, s_arg))
                for x, r, _, _ in cases
            ]
            torch.cuda.synchronize()
            for rows, o, (_, _, v, mag) in zip(rows_list, outs, cases):
                check(f"eager {tag}", rows, o, v, mag, quant)
            xs = [c[0].clone() for c in cases]
            rs = [c[1].clone() for c in cases]
            for x, r in zip(xs, rs):
                op(x, r, w, EPS, s_arg)
            torch.cuda.synchronize()
            dist.barrier()
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                gouts = [op(x, r, w, EPS, s_arg) for x, r in zip(xs, rs)]
            for seed in (100, 200):
                new = [inputs(r, seed + i) for i, r in enumerate(rows_list)]
                for x, r, n in zip(xs, rs, new):
                    x.copy_(n[0])
                    r.copy_(n[1])
                torch.cuda.synchronize()
                dist.barrier()
                gr.replay()
                torch.cuda.synchronize()
                for rows, o, n in zip(rows_list, gouts, new):
                    check(f"graph {tag} seed {seed}", rows, o, n[2], n[3], quant)
            del gr

        # the replicated-residual contract: the debug check must reject a
        # residual that differs between ranks
        os.environ["TL2_CHECK_REPLICATED"] = "1"
        try:
            x0 = torch.zeros(4, H, dtype=torch.bfloat16, device=dev)
            op(x0, torch.ones_like(x0), w, EPS)  # replicated: accepted
            try:
                op(x0, torch.full_like(x0, float(rank)), w, EPS)
                failures.append(f"rank {rank}: a per-rank residual was not rejected")
            except ValueError:
                pass
        finally:
            del os.environ["TL2_CHECK_REPLICATED"]
        torch.cuda.synchronize()
        dist.barrier()
        op.close()
        return failures
    finally:
        dist.destroy_process_group()


def _run(world, rows_list, offset):
    ensure_spawn_method()
    init_method = get_distributed_init_method(get_ip(), get_open_port())
    with mp.Pool(processes=world) as pool:
        results = [
            pool.apply_async(_worker, (r, world, init_method, rows_list, offset))
            for r in range(world)
        ]
        return [f for r in results for f in r.get(timeout=1800)]


@pytest.mark.parametrize("world,rows_idx,offset", CASES)
def test_all_reduce_add_rmsnorm(world, rows_idx, offset):
    if torch.cuda.device_count() < world + offset:
        pytest.skip(f"needs {world + offset} GPUs")
    failures = _run(world, ROW_LISTS[rows_idx], offset)
    assert not failures, "\n".join(failures[:20])


if __name__ == "__main__":  # CI runs the multi-GPU tests as scripts
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_multigpu_args(
        parser, tp_choices=(2, 4, 8), dtypes=None, tp_flags=("-t", "--world-size")
    )
    args = parser.parse_args()
    tps, _ = resolve_multigpu_args(args)
    if SKIP or not tps:
        logger.warning(
            "test_all_reduce_add_rmsnorm skipped: needs 2 or more gfx950 GPUs"
        )
    else:
        if args.full:
            cases = [c for c in CASES if c[0] in tps]
        else:
            cases = [(world, 0, 0) for world in tps]
        for world, rows_idx, offset in cases:
            if torch.cuda.device_count() < world + offset:
                logger.warning(
                    f"test_all_reduce_add_rmsnorm: {world} GPUs skipped, not enough GPUs"
                )
                continue
            test_all_reduce_add_rmsnorm(world, rows_idx, offset)
            logger.info(
                f"test_all_reduce_add_rmsnorm: {world} GPUs, row list {rows_idx}, "
                f"device offset {offset} passed"
            )
