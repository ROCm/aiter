# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""
TlLamport2QRMSNorm (aiter/ops/triton/comms/fused/all_reduce_add_rmsnorm_compressed.py):
fused
all-reduce + residual add + RMSNorm whose two-shot calls of >= q_min_rows rows
send the all-gather as fp8 (one fp32 scale, amax / 448, per 128 values).

Compressed calls: residual_out vs the fp32 sum + residual, rounded to bf16,
then quantized and dequantized the same way, with one fp8 step of slack for
rounding ties. Smaller calls run the exact path: residual_out within 1 ulp or
the fp32 error bound. Both: out vs the RMSNorm of the kernel's own
residual_out, all ranks bit-identical, eager and HIP graph replay, bf16 and
static fp8 output. Runs on 4 and 8 gfx950 GPUs (compressed and exact calls) and
on 2 (compression is off with 2 GPUs: every call must take the exact path),
including a 2-rank group on devices 2-3 (group rank != device). A timeout test:
one of 4 ranks skips a compressed call, the others must stop with an error
record instead of hanging, and work again after reset().

    python3 op_tests/multigpu_tests/triton_test/test_all_reduce_add_rmsnorm_compressed.py
    python3 -m pytest -q op_tests/multigpu_tests/triton_test/test_all_reduce_add_rmsnorm_compressed.py
"""

import multiprocessing as mp

import pytest
import torch
import torch.distributed as dist

from aiter import logger
from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port
from aiter.ops.triton.utils._triton import arch_info
from aiter.test_common import ensure_spawn_method

H, EPS, SCALE = 8192, 1e-6, 0.05
Q_MIN = 512  # compressed from 512 rows here (default 1024), to cover more sizes
CONFIG = {"WS_BLK": 64, "Q_MIN_ROWS": Q_MIN}
# Row counts mixing exact calls (< Q_MIN, and one-shot <= 4) and compressed
# ones, including uneven parts (1027, 2047) and back-to-back mode changes.
ROW_LISTS = [
    [1, 300, 4, 1027, 64, 2048, 256, 5, 513],
    [256, 1, 2047, 4, 1024, 3, 600, 2048],
    # At hidden=512 each row fills one chunk. These sizes change the tail
    # within a two-chunk receive tile as the inbox rotates.
    [513, 522, 545, 513, 530, 513],
]
# Offset 2 puts group ranks 0-1 on devices 2-3.
CASES = [(w, i, 0, H) for w in (2, 4, 8) for i in (0, 1)] + [
    (2, 0, 2, H),
    (4, 2, 0, 512),
    (8, 2, 0, 512),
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


def _worker(rank, world, init_method, rows_list, offset, hidden):
    from aiter.ops.triton.comms.fused.all_reduce_add_rmsnorm_compressed import (
        TlLamport2QRMSNorm,
    )

    torch.cuda.set_device(rank + offset)
    dev = torch.device("cuda", rank + offset)
    dist.init_process_group(
        "gloo", init_method=init_method, rank=rank, world_size=world
    )
    try:
        op = TlLamport2QRMSNorm(
            rank, world, hidden, max(rows_list), config=CONFIG
        )  # device: the current one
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
        n_compressed = sum(op.compressed(r) for r in rows_list)
        if world >= 4 and not n_compressed:
            failures.append(f"rank {rank}: no compressed row count in {rows_list}")
        if world < 4 and n_compressed:
            failures.append(f"rank {rank}: compression must be off with {world} GPUs")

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
                n = int((d > tol).sum()) + int(res_out.isnan().sum())
            else:
                # exact path: the kernel adds the ranks as a tree, not in rank
                # order; allow 1 ulp or the fp32 bound world * 2^-24 * sum |terms|
                v = s.to(torch.bfloat16)
                dr = (res_out.view(torch.int16).int() - v.view(torch.int16).int()).abs()
                n = int(
                    (
                        (dr > 1)
                        & ((res_out.float() - v.float()).abs() > world * 2.0**-24 * mag)
                    ).sum()
                )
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

        def check(tag, rows, o, s, mag, quant):
            kind = "compressed" if op.compressed(rows) else "exact"
            if bad(rows, *o, s, mag, quant):
                failures.append(f"rank {rank} {tag} rows {rows} ({kind}): wrong values")
            if ranks_differ(*o):
                failures.append(f"rank {rank} {tag} rows {rows} ({kind}): ranks differ")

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


def _run(world, rows_list, offset, hidden):
    ensure_spawn_method()
    init_method = get_distributed_init_method(get_ip(), get_open_port())
    with mp.Pool(processes=world) as pool:
        results = [
            pool.apply_async(
                _worker, (r, world, init_method, rows_list, offset, hidden)
            )
            for r in range(world)
        ]
        return [f for r in results for f in r.get(timeout=1800)]


def _timeout_worker(rank, world, init_method):
    """Rank 3 skips a compressed call: the waits of the other ranks must time out
    with an error record in every rank's inbox instead of hanging; after reset()
    all ranks must work again."""
    import time

    from aiter.ops.triton.comms.fused.all_reduce_add_rmsnorm_compressed import (
        TlLamport2QRMSNorm,
    )

    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group(
        "gloo", init_method=init_method, rank=rank, world_size=world
    )
    try:
        rows = Q_MIN
        op = TlLamport2QRMSNorm(rank, world, H, rows, config=CONFIG, timeout_s=0.5)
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


@pytest.mark.parametrize("world,rows_idx,offset,hidden", CASES)
def test_all_reduce_add_rmsnorm_compressed(world, rows_idx, offset, hidden):
    if torch.cuda.device_count() < world + offset:
        pytest.skip(f"needs {world + offset} GPUs")
    failures = _run(world, ROW_LISTS[rows_idx], offset, hidden)
    assert not failures, "\n".join(failures[:20])


if __name__ == "__main__":  # CI runs the multi-GPU tests as scripts
    if SKIP:
        logger.warning(
            "test_all_reduce_add_rmsnorm_compressed skipped: needs gfx950 GPUs"
        )
    else:
        for world, rows_idx, offset, hidden in CASES:
            if torch.cuda.device_count() < world + offset:
                logger.warning(
                    f"test_all_reduce_add_rmsnorm_compressed: {world} GPUs skipped, "
                    "not enough GPUs"
                )
                continue
            test_all_reduce_add_rmsnorm_compressed(world, rows_idx, offset, hidden)
            logger.info(
                f"test_all_reduce_add_rmsnorm_compressed: {world} GPUs, row list {rows_idx}, "
                f"device offset {offset}, hidden {hidden} passed"
            )
        if torch.cuda.device_count() >= 4:
            test_all_reduce_add_rmsnorm_compressed_timeout()
            logger.info("test_all_reduce_add_rmsnorm_compressed_timeout passed")
