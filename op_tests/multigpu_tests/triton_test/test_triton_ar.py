# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""
TritonAllReduce (aiter/ops/triton/comms/triton_ar.py) vs the fp32 sum: bf16, fp16,
sizes across one-shot / two-shot and uneven parts, calls that alternate the
modes back to back, and a HIP graph replayed with new data. All ranks must
get the same bits. Runs on 2, 4 and 8 gfx950 GPUs, with one-shot forced up to
4 MB, and with each rank seeing only its own GPU (device 0 in every process).

Arguments (script; pytest runs every case of CASES, bf16 and fp16, and the
time-out check):
  default  one case: the largest world size of 2 / 4 / 8 that fits (8 with 8
           GPUs), bf16, the default one-shot range, every GPU visible to every
           rank: one process group (what CI runs).
  --full   every case of CASES that fits, bf16 and fp16, then the time-out
           check (two ranks).
  -t / -d given explicitly override the world sizes / dtypes.

    python3 op_tests/multigpu_tests/triton_test/test_triton_ar.py
    python3 op_tests/multigpu_tests/triton_test/test_triton_ar.py --full
    python3 -m pytest -q op_tests/multigpu_tests/triton_test/test_triton_ar.py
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

# Elements. One-shot is <= 32768 bf16 elements (64 KB); 32776, 65544, 1048584
# give uneven two-shot parts.
SIZES = [
    8,
    1024,
    4096,
    32768,
    32776,
    65536,
    65544,
    262144,
    1048576,
    1048584,
    8,
    4194304,
    1024,
]
# odd last dimension, numel a multiple of 8: one-shot and two-shot sizes
ODD_SHAPES = [(8, 3), (16, 1027), (2048, 1025)]
# (GPUs, one_shot_bytes, one visible GPU per rank)
CASES = [
    (2, None, False),
    (4, None, False),
    (4, 4 << 20, False),
    (4, None, True),
    (8, None, False),
    (8, 4 << 20, False),
]

ALL_DTYPES = (torch.bfloat16, torch.float16)

SKIP = arch_info.get_arch() != "gfx950"
pytestmark = pytest.mark.skipif(SKIP, reason="needs gfx950 GPUs")


def _worker(rank, world, init_method, one_shot_bytes, own_gpu, dtypes):
    from aiter.ops.triton.comms.triton_ar import TritonAllReduce

    local = 0 if own_gpu else rank
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    dist.init_process_group(
        "gloo", init_method=init_method, rank=rank, world_size=world
    )
    try:
        kw = {"one_shot_bytes": one_shot_bytes} if one_shot_bytes else {}
        ar = TritonAllReduce(dist.group.WORLD, max_bytes=max(SIZES) * 2, **kw)

        def inputs(n, seed, dtype):
            g = torch.Generator(device=dev).manual_seed(seed)
            xs = [
                torch.randn(n, generator=g, dtype=torch.float32, device=dev).to(dtype)
                for _ in range(world)
            ]
            ref = xs[0].float()
            mag = xs[0].float().abs()
            for t in xs[1:]:
                ref = ref + t.float()
                mag = mag + t.float().abs()
            return xs[rank], (ref.to(dtype), mag)

        failures = []

        def check(tag, n, y, ref_mag):
            # The kernel adds the ranks as a tree, the reference in rank order.
            # Allow 1 ulp, or the fp32 error bound world * 2^-24 * sum |x_i|:
            # where values cancel, both fp32 orders round differently from the
            # exact sum (8 ranks: -2.86e-6 vs -2.98e-6, exact -2.94e-6, for
            # values summing to 6.67 in magnitude). All ranks must still agree.
            ref, mag = ref_mag
            d = (y.view(torch.int16).int() - ref.view(torch.int16).int()).abs()
            bound = world * 2.0**-24 * mag
            bad = (d > 1) & ((y.float() - ref.float()).abs() > bound)
            if bad.any():
                idx = bad.nonzero().flatten()[:8].tolist()
                failures.append(
                    f"rank {rank} {tag} n={n}: {int(bad.sum())} values off "
                    f"by > 1 ulp and the fp32 error bound (first at {idx})"
                )
            mine = y.view(torch.int16).to(torch.int32).cpu()  # gloo has no int16
            parts = [torch.empty_like(mine) for _ in range(world)]
            dist.all_gather(parts, mine)
            if not all(torch.equal(parts[0], p) for p in parts):
                failures.append(f"rank {rank} {tag} n={n}: ranks differ")

        for dtype in dtypes:
            tag = str(dtype).split(".")[-1]
            cases = [inputs(n, i, dtype) for i, n in enumerate(SIZES)]
            outs = [ar(x) for x, _ in cases]
            torch.cuda.synchronize()
            for n, y, (_, ref) in zip(SIZES, outs, cases):
                check(f"eager {tag}", n, y, ref)
            xs = [c[0].clone() for c in cases]
            for x in xs:
                ar(x)
            torch.cuda.synchronize()
            dist.barrier()
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                gouts = [ar(x) for x in xs]
            for seed in (100, 200):
                new = [inputs(n, seed + i, dtype) for i, n in enumerate(SIZES)]
                for x, nw in zip(xs, new):
                    x.copy_(nw[0])
                torch.cuda.synchronize()
                dist.barrier()
                gr.replay()
                torch.cuda.synchronize()
                for n, y, nw in zip(SIZES, gouts, new):
                    check(f"graph {tag} seed {seed}", n, y, nw[1])
            del gr
            # N-D inputs with an odd last dimension (one-shot and two-shot):
            # a contiguous (8, 3) tensor cannot be viewed as int32 directly
            for i, shape in enumerate(ODD_SHAPES):
                x, ref = inputs(shape[0] * shape[1], 300 + i, dtype)
                y = ar(x.view(shape))
                torch.cuda.synchronize()
                if y.shape != shape:
                    failures.append(
                        f"rank {rank} {tag} shape {shape}: output shape {tuple(y.shape)}"
                    )
                check(f"shape {shape} {tag}", x.numel(), y.view(-1), ref)
        if ar.error() != [0, 0, 0, 0]:
            failures.append(f"rank {rank}: error record {ar.error()}")
        dist.barrier()
        ar.close()
        return failures
    finally:
        dist.destroy_process_group()


def _run(world, one_shot_bytes, own_gpu, dtypes=ALL_DTYPES):
    ensure_spawn_method()
    init_method = get_distributed_init_method(get_ip(), get_open_port())
    env = os.environ.get("HIP_VISIBLE_DEVICES") or os.environ.get(
        "CUDA_VISIBLE_DEVICES"
    )
    visible = (
        env.split(",") if env else [str(i) for i in range(torch.cuda.device_count())]
    )
    # One process per rank. With own_gpu, each starts with HIP_VISIBLE_DEVICES
    # naming only its GPU (device 0 in that process, so device != rank); it
    # must be in the environment at spawn, as importing this module already
    # initializes HIP (arch_info.get_arch()).
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    procs = []
    saved = os.environ.get("HIP_VISIBLE_DEVICES")
    try:
        for r in range(world):
            if own_gpu:
                os.environ["HIP_VISIBLE_DEVICES"] = visible[r]
            p = ctx.Process(
                target=_proc,
                args=(queue, r, world, init_method, one_shot_bytes, own_gpu, dtypes),
            )
            p.start()
            procs.append(p)
    finally:
        if saved is None:
            os.environ.pop("HIP_VISIBLE_DEVICES", None)
        else:
            os.environ["HIP_VISIBLE_DEVICES"] = saved
    failures = []
    for _ in range(world):
        failures += queue.get(timeout=1800)
    for p in procs:
        p.join(timeout=60)
        if p.exitcode != 0:
            failures.append(f"a rank process exited with code {p.exitcode}")
    return failures


def _proc(queue, *args):
    try:
        queue.put(_worker(*args))
    # any error is reported, so the parent never waits for a dead rank
    except Exception as e:  # noqa: BLE001
        queue.put([f"rank {args[0]}: {type(e).__name__}: {e}"])


def _timeout_worker(rank, world, init_method):
    """Rank 1 skips a call: rank 0's wait must time out with an error record in every
    rank's buffer instead of hanging; after reset() both ranks must work again."""
    import time

    from aiter.ops.triton.comms.triton_ar import TritonAllReduce

    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group(
        "gloo", init_method=init_method, rank=rank, world_size=world
    )
    try:
        ar = TritonAllReduce(dist.group.WORLD, max_bytes=1 << 20, timeout_s=0.5)
        failures = []
        x = torch.ones(4096, dtype=torch.bfloat16, device=dev)
        # one call on both ranks first: the kernel is compiled before the missed
        # call, so compile time cannot pass the 0.5 s limit afterwards
        y = ar(x)
        torch.cuda.synchronize()
        if not torch.equal(y, torch.full_like(x, 2.0)):
            failures.append(f"rank {rank}: wrong sum before the missed call")
        dist.barrier()
        if rank == 0:
            t = time.perf_counter()
            ar(x)
            torch.cuda.synchronize()
            if time.perf_counter() - t > 30:
                failures.append("rank 0: the timed-out call took more than 30 s")
        dist.barrier()  # rank 1 never called: rank 0 timed out and recorded it
        rec = ar.error()
        if rec[0] != 1 or rec[1] != 0 or rec[3] != 1:  # flag, rank 0, one-shot site
            failures.append(f"rank {rank}: error record {rec}, expected [1, 0, _, 1]")
        ar.reset()
        if ar.error() != [0, 0, 0, 0]:
            failures.append(f"rank {rank}: error record {ar.error()} after reset()")
        y = ar(x * (rank + 1))  # both ranks now: 1 + 2 = 3
        torch.cuda.synchronize()
        if not torch.equal(y, torch.full_like(x, 3.0)):
            failures.append(f"rank {rank}: wrong sum after reset()")
        dist.barrier()
        ar.close()
        return failures
    finally:
        dist.destroy_process_group()


def test_triton_ar_timeout():
    if torch.cuda.device_count() < 2:
        pytest.skip("needs 2 GPUs")
    ensure_spawn_method()
    init_method = get_distributed_init_method(get_ip(), get_open_port())
    with mp.get_context("spawn").Pool(processes=2) as pool:
        results = [
            pool.apply_async(_timeout_worker, (r, 2, init_method)) for r in range(2)
        ]
        failures = [f for r in results for f in r.get(timeout=600)]
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize("world,one_shot_bytes,own_gpu", CASES)
def test_triton_ar(world, one_shot_bytes, own_gpu):
    if torch.cuda.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    failures = _run(world, one_shot_bytes, own_gpu)
    assert not failures, "\n".join(failures[:20])


if __name__ == "__main__":  # CI runs the multi-GPU tests as scripts
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_multigpu_args(
        parser,
        tp_choices=(2, 4, 8),
        dtypes=("bf16", "fp16"),
        tp_flags=("-t", "--world-size"),
    )
    args = parser.parse_args()
    tps, dts = resolve_multigpu_args(args)
    if SKIP or not tps:
        logger.warning("test_triton_ar skipped: needs 2 or more gfx950 GPUs")
    else:
        if args.full:
            cases = [c for c in CASES if c[0] in tps]
        else:
            cases = [(world, None, False) for world in tps]
        for world, one_shot_bytes, own_gpu in cases:
            failures = _run(world, one_shot_bytes, own_gpu, tuple(dts))
            assert not failures, "\n".join(failures[:20])
            logger.info(
                "test_triton_ar: %d GPUs, one_shot_bytes=%s, own_gpu=%s, %s passed",
                world,
                one_shot_bytes,
                own_gpu,
                [str(d).split(".")[-1] for d in dts],
            )
        if args.full:
            test_triton_ar_timeout()
            logger.info("test_triton_ar_timeout passed")
