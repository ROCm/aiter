# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""
TritonAllReduce(fp8=True) (aiter/ops/triton/comms/triton_ar.py), the lossy fp8
all-gather mode, vs the fp32 sum quantized the same way (one scale, amax /
448, per 128 values), with one fp8 step of slack for rounding ties. bf16 and
fp16, uneven sizes, eager and HIP graph replay. All ranks must get the same
bits. Runs on 2, 4 and 8 gfx950 GPUs.

    python3 op_tests/multigpu_tests/triton_test/test_triton_ar_fp8.py
    python3 -m pytest -q op_tests/multigpu_tests/triton_test/test_triton_ar_fp8.py
"""

import multiprocessing as mp

import pytest
import torch
import torch.distributed as dist

from aiter import logger
from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port
from aiter.ops.triton.utils._triton import arch_info
from aiter.test_common import ensure_spawn_method

# Elements, all above the 64 KB one-shot limit (fp8 applies to two-shot only).
SIZES = [65544, 262144, 1048576, 1048584, 4194304, 4194312, 262152]
WORLDS = [2, 4, 8]

SKIP = arch_info.get_arch() != "gfx950"
pytestmark = pytest.mark.skipif(SKIP, reason="needs gfx950 GPUs")


def _qref(s, dtype):
    """the fp32 sum s, rounded to dtype, quantized per 128 values and back"""
    v = s.to(dtype).float()
    n = v.numel()
    vp = torch.nn.functional.pad(v, (0, (-n) % 128)).view(-1, 128)
    sc = vp.abs().amax(1, keepdim=True) / 448.0
    sc = torch.where(sc > 0, sc, torch.ones_like(sc))
    q = (vp / sc).clamp(-448, 448).to(torch.float8_e4m3fn).float() * sc
    return q.flatten()[:n].to(dtype)


def _worker(rank, world, init_method):
    from aiter.ops.triton.comms.triton_ar import TritonAllReduce

    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group(
        "gloo", init_method=init_method, rank=rank, world_size=world
    )
    try:
        ar = TritonAllReduce(dist.group.WORLD, max_bytes=max(SIZES) * 2, fp8=True)
        failures = []
        for dtype in (torch.bfloat16, torch.float16):

            def inputs(n, seed, dtype=dtype):
                g = torch.Generator(device=dev).manual_seed(seed)
                xs = [
                    torch.randn(n, generator=g, dtype=torch.float32, device=dev).to(
                        dtype
                    )
                    for _ in range(world)
                ]
                return xs[rank], sum(t.float() for t in xs)

            def check(tag, n, y, s, dtype=dtype):
                ref = _qref(s, dtype)
                # one fp8 step (12.5% of the value, or the subnormal step) of
                # slack: values at a rounding tie may round either way
                d = (y.float() - ref.float()).abs()
                sc = (
                    torch.nn.functional.pad(s.abs(), (0, (-n) % 128))
                    .view(-1, 128)
                    .amax(1, keepdim=True)
                    / 448
                )
                tol = (
                    0.126 * ref.float().abs()
                    + sc.expand(-1, 128).flatten()[:n] * 2.0**-8
                )
                bad = (d > tol) | y.isnan()
                if bad.any():
                    failures.append(
                        f"rank {rank} {tag} n={n}: {int(bad.sum())} values off the "
                        f"fp8 reference (first at {bad.nonzero().flatten()[:4].tolist()})"
                    )
                mine = y.view(torch.int16).int().cpu()  # gloo has no int16
                parts = [torch.empty_like(mine) for _ in range(world)]
                dist.all_gather(parts, mine)
                if not all(torch.equal(parts[0], p) for p in parts):
                    failures.append(f"rank {rank} {tag} n={n}: ranks differ")

            tag = str(dtype).split(".")[-1]
            cases = [inputs(n, i) for i, n in enumerate(SIZES)]
            outs = [ar(x, fp8=True) for x, _ in cases]
            torch.cuda.synchronize()
            for n, y, (_, s) in zip(SIZES, outs, cases):
                check(f"eager {tag}", n, y, s)
            xs = [c[0].clone() for c in cases]
            for x in xs:
                ar(x, fp8=True)
            torch.cuda.synchronize()
            dist.barrier()
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                gouts = [ar(x, fp8=True) for x in xs]
            for seed in (100, 200):
                new = [inputs(n, seed + i) for i, n in enumerate(SIZES)]
                for x, nw in zip(xs, new):
                    x.copy_(nw[0])
                torch.cuda.synchronize()
                dist.barrier()
                gr.replay()
                torch.cuda.synchronize()
                for n, y, nw in zip(SIZES, gouts, new):
                    check(f"graph {tag} seed {seed}", n, y, nw[1])
            del gr
        if ar.error() != [0, 0, 0, 0]:
            failures.append(f"rank {rank}: error record {ar.error()}")
        dist.barrier()
        ar.close()
        return failures
    finally:
        dist.destroy_process_group()


def _run(world):
    ensure_spawn_method()
    init_method = get_distributed_init_method(get_ip(), get_open_port())
    with mp.Pool(processes=world) as pool:
        results = [
            pool.apply_async(_worker, (r, world, init_method)) for r in range(world)
        ]
        return [f for r in results for f in r.get(timeout=1800)]


@pytest.mark.parametrize("world", WORLDS)
def test_triton_ar_fp8(world):
    if torch.cuda.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    failures = _run(world)
    assert not failures, "\n".join(failures[:20])


if __name__ == "__main__":  # CI runs the multi-GPU tests as scripts
    if SKIP:
        logger.warning("test_triton_ar_fp8 skipped: needs gfx950 GPUs")
    else:
        for world in WORLDS:
            if torch.cuda.device_count() < world:
                logger.warning(
                    "test_triton_ar_fp8: %d GPUs skipped, not enough GPUs", world
                )
                continue
            test_triton_ar_fp8(world)
            logger.info("test_triton_ar_fp8: %d GPUs passed", world)
