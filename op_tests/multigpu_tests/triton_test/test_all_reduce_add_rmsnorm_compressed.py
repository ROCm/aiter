# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Test exact and compressed TlLamport2RMSNorm accuracy on gfx950.

Use --full to add every row list and timeout recovery to the default single-group run.
"""

import argparse
import multiprocessing as mp

import pytest
import torch
import torch.distributed as dist

from aiter import logger
from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port
from aiter.ops.triton.utils._triton import arch_info
from aiter.test_common import (
    add_multigpu_args,
    ensure_spawn_method,
    ranks_differ,
    resolve_multigpu_args,
)

H, EPS, SCALE = 8192, 1e-6, 0.05
WORLD_SIZES = (4, 8)
CASES = [
    (world, rows_idx, hidden)
    for world in WORLD_SIZES
    for rows_idx, hidden in ((0, H), (1, H), (2, 512))
]

SKIP = arch_info.get_arch() != "gfx950"
pytestmark = pytest.mark.skipif(SKIP, reason="needs gfx950 GPUs")


def _qdq(v):
    """per-128-value fp8 quantize + dequantize of bf16 v (flat), as the kernel;
    returns the values and each value's group scale"""
    f = v.float().flatten()
    n = f.numel()
    g = torch.nn.functional.pad(f, (0, (-n) % 128)).view(-1, 128)
    sc = g.abs().amax(1, keepdim=True) / 448.0
    sc = torch.where(sc > 0, sc, torch.ones_like(sc))
    q = (g / sc).clamp(-448, 448).to(torch.float8_e4m3fn).float() * sc
    return (
        q.flatten()[:n].view(v.shape).to(torch.bfloat16),
        sc.expand(-1, 128).flatten()[:n].view(v.shape),
    )


def _make_case(rank, world, hidden, rows_idx, **kwargs):
    """Size the inbox before registration using the operator's current threshold."""
    from aiter.ops.triton.comms.fused.all_reduce_add_rmsnorm import TlLamport2RMSNorm

    def make_op(max_rows):
        return TlLamport2RMSNorm(
            rank, world, hidden, max_rows, fp8_all_gather=True, **kwargs
        )

    op = make_op(2048)
    # Compression can only start on a two-shot call.
    edge = max(op.one_max + 1, op.q_min)
    if rows_idx is None:
        rows = [edge]
    elif rows_idx == 0:
        rows = [1, edge - 1, edge, 4, 1027, 64, 2048, 256, 5, edge + 1]
    elif rows_idx == 1:
        rows = [256, 1, 2047, 4, 1024, 3, edge - 1, edge, 2048]
    else:
        # At hidden=512 each row fills one chunk. Vary the tail as the inbox rotates.
        rows = [edge + delta for delta in (-1, 0, 1, 10, 33, 1, 18, 1)]
    if max(rows) != op.max_rows:
        op = make_op(max(rows))
    return op, rows


def _worker(rank, world, init_method, rows_idx, hidden):
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group(
        "gloo", init_method=init_method, rank=rank, world_size=world
    )
    try:
        op, rows_list = _make_case(rank, world, hidden, rows_idx)
        op.register(dist.group.WORLD)
        w = (
            torch.rand(
                hidden,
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
                torch.randn(rows, hidden, generator=g, dtype=torch.bfloat16, device=dev)
                for _ in range(world)
            ]
            # the same on every rank (same seed): the op requires a replicated
            # residual, as in tensor parallelism
            res = torch.randn(
                rows, hidden, generator=g, dtype=torch.bfloat16, device=dev
            )
            s = sum(t.float() for t in xs) + res.float()
            mag = sum(t.float().abs() for t in xs) + res.float().abs()
            return xs[rank], res, s, mag

        def bad(rows, out, res_out, s, mag, quant):
            if op.compressed(rows):
                ref, gsc = _qdq(s.to(torch.bfloat16))
                # one fp8 step at the value (1/8 relative for e4m3) or the
                # subnormal step of its group
                tol = 0.126 * ref.float().abs() + gsc * 2.0**-9 + 1e-30
                d = (res_out.float() - ref.float()).abs()
                residual_errors = d > tol
            else:
                # exact path: the kernel adds the ranks as a tree, not in rank
                # order; allow 1 ulp or the fp32 bound world * 2^-24 * sum |terms|
                v = s.to(torch.bfloat16)
                dr = (res_out.view(torch.int16).int() - v.view(torch.int16).int()).abs()
                residual_errors = (dr > 1) & (
                    (res_out.float() - v.float()).abs() > world * 2.0**-24 * mag
                )
            n = int((residual_errors | res_out.isnan()).sum())
            # out: the norm of the kernel's own residual_out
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

        def check(tag, rows, o, s, mag, quant):
            if bad(rows, *o, s, mag, quant):
                failures.append(f"rank {rank} {tag} rows {rows}: wrong values")
            if ranks_differ(*o):
                failures.append(f"rank {rank} {tag} rows {rows}: ranks differ")

        for quant in (False, True):
            s_arg = sc if quant else None
            tag = "fp8" if quant else "bf16"
            cases = [inputs(r, i) for i, r in enumerate(rows_list)]
            outs = [
                tuple(t.clone() for t in op(x, r, w, EPS, s_arg))
                for x, r, _, _ in cases
            ]
            torch.cuda.synchronize()
            for rows, o, (_, _, s, mag) in zip(rows_list, outs, cases):
                check(f"eager {tag}", rows, o, s, mag, quant)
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
        if op.error() != [0, 0, 0, 0]:
            failures.append(f"rank {rank}: error record {op.error()}")
        dist.barrier()
        op.close()
        return failures
    finally:
        dist.destroy_process_group()


def _run(world, rows_idx, hidden):
    ensure_spawn_method()
    init_method = get_distributed_init_method(get_ip(), get_open_port())
    with mp.Pool(processes=world) as pool:
        results = [
            pool.apply_async(_worker, (r, world, init_method, rows_idx, hidden))
            for r in range(world)
        ]
        return [f for r in results for f in r.get(timeout=1800)]


def _timeout_worker(rank, world, init_method):
    """Rank 3 skips a compressed call: the waits of the other ranks must time out
    with an error record in every rank's inbox instead of hanging; after reset()
    all ranks must work again."""
    import time

    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group(
        "gloo", init_method=init_method, rank=rank, world_size=world
    )
    try:
        op, (rows,) = _make_case(rank, world, H, None, timeout_s=0.5)
        op.register(dist.group.WORLD)
        failures = []
        w = torch.ones(H, dtype=torch.bfloat16, device=dev)
        x = torch.ones(rows, H, dtype=torch.bfloat16, device=dev)
        z = torch.zeros_like(x)  # residual_out = the sum
        # one call on all ranks first: the kernel is compiled before the missed
        # call, so compile time cannot pass the 0.5 s limit afterwards
        _, r = op(x, z, w, EPS)
        torch.cuda.synchronize()
        if not torch.equal(r, torch.full_like(x, float(world))):
            failures.append(f"rank {rank}: wrong sum before the missed call")
        dist.barrier()
        if rank != world - 1:
            t = time.perf_counter()
            op(x, z, w, EPS)
            torch.cuda.synchronize()
            if time.perf_counter() - t > 30:
                failures.append(f"rank {rank}: the timed-out call took more than 30 s")
        dist.barrier()  # the last rank never called: the others timed out
        rec = op.error()
        if rec[0] != 1 or rec[1] == world - 1 or rec[3] != 1:  # reduce-scatter site
            failures.append(f"rank {rank}: error record {rec}, expected [1, _, _, 1]")
        op.reset()
        if torch.count_nonzero(op.qcnt).item():
            failures.append(f"rank {rank}: nonzero FP8 round counters after reset()")
        if op.error() != [0, 0, 0, 0]:
            failures.append(f"rank {rank}: error record {op.error()} after reset()")
        _, r = op(x * (rank + 1), z, w, EPS)  # 1 + 2 + ... + world
        torch.cuda.synchronize()
        if not torch.equal(r, torch.full_like(x, world * (world + 1) / 2)):
            failures.append(f"rank {rank}: wrong sum after reset()")
        dist.barrier()
        op.close()
        return failures
    finally:
        dist.destroy_process_group()


def test_all_reduce_add_rmsnorm_compressed_timeout():
    if torch.cuda.device_count() < 4:
        pytest.skip("needs 4 GPUs")
    ensure_spawn_method()
    init_method = get_distributed_init_method(get_ip(), get_open_port())
    with mp.Pool(processes=4) as pool:
        results = [
            pool.apply_async(_timeout_worker, (r, 4, init_method)) for r in range(4)
        ]
        failures = [f for r in results for f in r.get(timeout=600)]
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize("world,rows_idx,hidden", CASES)
def test_all_reduce_add_rmsnorm_compressed(world, rows_idx, hidden):
    if torch.cuda.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    failures = _run(world, rows_idx, hidden)
    assert not failures, "\n".join(failures[:20])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_multigpu_args(
        parser, tp_choices=WORLD_SIZES, dtypes=None, tp_flags=("-t", "--world-size")
    )
    args = parser.parse_args()
    if args.tp and not set(args.tp).issubset(WORLD_SIZES):
        parser.error(f"supported world sizes are {WORLD_SIZES}")
    tps, _ = resolve_multigpu_args(args)
    if SKIP or not tps:
        logger.warning(
            "test_all_reduce_add_rmsnorm_compressed skipped: needs at least 4 gfx950 GPUs"
        )
    else:
        cases = (
            [c for c in CASES if c[0] in tps] if args.full else [(w, 0, H) for w in tps]
        )
        for world, rows_idx, hidden in cases:
            if torch.cuda.device_count() < world:
                logger.warning(
                    "test_all_reduce_add_rmsnorm_compressed: %d GPUs skipped, "
                    "not enough GPUs",
                    world,
                )
                continue
            test_all_reduce_add_rmsnorm_compressed(world, rows_idx, hidden)
            logger.info(
                "test_all_reduce_add_rmsnorm_compressed: %d GPUs, row list %d, "
                "hidden %d passed",
                world,
                rows_idx,
                hidden,
            )
        if args.full and 4 in tps and torch.cuda.device_count() >= 4:
            test_all_reduce_add_rmsnorm_compressed_timeout()
            logger.info("test_all_reduce_add_rmsnorm_compressed_timeout passed")
