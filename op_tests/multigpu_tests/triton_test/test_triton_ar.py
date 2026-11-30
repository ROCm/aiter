# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""
TritonAllReduce (aiter/ops/triton/triton_ar) vs the fp32 sum: bf16 and fp16,
sizes across one-shot / two-shot and uneven parts, calls that alternate the
modes back to back, and a HIP graph replayed with new data. All ranks must
get the same bits. Runs on 2 and 4 gfx950 GPUs, and with one-shot forced up
to 4 MB.

    python3 op_tests/multigpu_tests/triton_test/test_triton_ar.py
    python3 -m pytest -q op_tests/multigpu_tests/triton_test/test_triton_ar.py
"""
import multiprocessing as mp

import pytest
import torch
import torch.distributed as dist

from aiter import logger
from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port
from aiter.ops.triton.utils._triton import arch_info
from aiter.test_common import ensure_spawn_method

# Elements. One-shot is <= 32768 bf16 elements (64 KB); 32776, 65544, 1048584
# give uneven two-shot parts.
SIZES = [8, 1024, 4096, 32768, 32776, 65536, 65544, 262144, 1048576, 1048584,
         8, 4194304, 1024]
CASES = [(2, None), (4, None), (4, 4 << 20)]  # (GPUs, one_shot_bytes)

SKIP = arch_info.get_arch() != "gfx950"
pytestmark = pytest.mark.skipif(SKIP, reason="needs gfx950 GPUs")


def _worker(rank, world, init_method, one_shot_bytes):
    from aiter.ops.triton.triton_ar import TritonAllReduce

    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=world)
    try:
        kw = {"one_shot_bytes": one_shot_bytes} if one_shot_bytes else {}
        ar = TritonAllReduce(rank, world, max_bytes=max(SIZES) * 2, **kw)
        ar.register(dist.group.WORLD)

        def inputs(n, seed, dtype):
            g = torch.Generator(device=dev).manual_seed(seed)
            xs = [torch.randn(n, generator=g, dtype=torch.float32, device=dev).to(dtype)
                  for _ in range(world)]
            ref = xs[0].float()
            for t in xs[1:]:
                ref = ref + t.float()
            return xs[rank], ref.to(dtype)

        failures = []

        def check(tag, n, y, ref):
            # tl.sum adds the ranks as a tree, not in rank order: with fp16
            # inputs the fp32 sum is not always exact, so allow 1 ulp
            d = (y.view(torch.int16).int() - ref.view(torch.int16).int()).abs()
            if (d > 1).any():
                idx = (d > 1).nonzero().flatten()[:8].tolist()
                failures.append(f"rank {rank} {tag} n={n}: {int((d > 1).sum())} values off "
                                f"by > 1 ulp from the fp32 sum (first at {idx})")
            mine = y.view(torch.int16).to(torch.int32).cpu()  # gloo has no int16
            parts = [torch.empty_like(mine) for _ in range(world)]
            dist.all_gather(parts, mine)
            if not all(torch.equal(parts[0], p) for p in parts):
                failures.append(f"rank {rank} {tag} n={n}: ranks differ")

        for dtype in (torch.bfloat16, torch.float16):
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
        dist.barrier()
        return failures
    finally:
        dist.destroy_process_group()


def _run(world, one_shot_bytes):
    from aiter.ops.triton.triton_ar.triton_ar import _load_ipc

    _load_ipc()  # build the IPC helper once, before the ranks start
    ensure_spawn_method()
    init_method = get_distributed_init_method(get_ip(), get_open_port())
    with mp.Pool(processes=world) as pool:
        results = [pool.apply_async(_worker, (r, world, init_method, one_shot_bytes))
                   for r in range(world)]
        return [f for r in results for f in r.get(timeout=1800)]


@pytest.mark.parametrize("world,one_shot_bytes", CASES)
def test_triton_ar(world, one_shot_bytes):
    if torch.cuda.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    failures = _run(world, one_shot_bytes)
    assert not failures, "\n".join(failures[:20])


if __name__ == "__main__":  # CI runs the multi-GPU tests as scripts
    if SKIP:
        logger.warning("test_triton_ar skipped: needs gfx950 GPUs")
    else:
        for world, one_shot_bytes in CASES:
            if torch.cuda.device_count() < world:
                logger.warning(f"test_triton_ar: {world} GPUs skipped, not enough GPUs")
                continue
            test_triton_ar(world, one_shot_bytes)
            logger.info(f"test_triton_ar: {world} GPUs, one_shot_bytes={one_shot_bytes} passed")
