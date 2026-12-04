# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import multiprocessing as mp

import pytest
import torch
import torch.distributed as dist

import aiter
from aiter import logger
from aiter.dist.parallel_state import get_tp_group
from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port
from aiter.ops.triton.comms.fused.all_reduce_rmsnorm_mxfp4 import (
    AllReduceRmsnormMxfp4,
    fused_all_reduce_rmsnorm_mxfp4,
)
from aiter.ops.triton.utils._triton import arch_info
from aiter.test_common import ensure_spawn_method

WORLD_SIZES = [2, 4, 8]
EPS = 1e-6
# (hidden, gemma, token counts). A count that is not a multiple of the world size
# is allowed. From 32 tokens the scale has the shuffled layout. The HIP graph check
# uses the first shape.
SHAPES = [
    (16384, False, [1, 5, 32, 128]),
    (8192, True, [3, 64, 256]),
    (7168, False, [2, 33]),
]
MAX_TOKENS = max(SHAPES[0][2])
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64)

SKIP = arch_info.get_arch() != "gfx950"
pytestmark = pytest.mark.skipif(SKIP, reason="needs gfx950")


def _reference(parts, residual, weight, eps, gemma):
    """The outputs of the op, on the CPU, with the scale not shuffled. The sum of
    squares has the order of the kernel."""
    tokens, hidden = residual.shape
    world = len(parts)
    h = parts[0].float()
    for p in parts[1:]:
        h = h + p.float()
    s = h.to(torch.bfloat16).float() + residual.float()
    res_out = s.to(torch.bfloat16)
    # Thread t of slice d holds the columns d S + 8t...
    sl = hidden // world
    threads = sl // 8
    waves = -(-threads // 64)
    v = s.view(tokens, world, threads, 8)
    sq = v[..., 0] * v[..., 0]
    for i in range(1, 8):
        sq = sq + v[..., i] * v[..., i]
    lanes = torch.zeros((tokens, world, waves * 64), dtype=torch.float32, device="cpu")
    lanes[..., :threads] = sq
    lanes = lanes.view(tokens, world, waves, 64)
    lane_ids = torch.arange(64, device="cpu")
    for off in (32, 16, 8, 4, 2, 1):
        lanes = lanes + lanes[..., lane_ids ^ off]
    part = lanes[..., 0, 0]
    for w in range(1, waves):
        part = part + lanes[..., w, 0]
    total = part[:, 0]
    for d in range(1, world):
        total = total + part[:, d]
    var = total / torch.tensor(float(hidden), dtype=torch.float32, device="cpu")
    eps32 = torch.tensor(eps, dtype=torch.float32, device="cpu")
    one = torch.tensor(1.0, dtype=torch.float32, device="cpu")
    rstd = one / torch.sqrt(var + eps32)
    w = weight.float()
    if gemma:
        w = w + 1.0
    y = ((s * rstd[:, None]) * w).to(torch.bfloat16).float()
    x_q, scale = _mxfp4(y)
    return x_q, scale, res_out


def _mxfp4(y):
    """MXFP4 of the fp32 y as per_1x32_f4_quant_hip: an E8M0 scale ceil_pow2(amax / 6)
    for each group of 32, and e2m1 values rounded to nearest even."""
    tokens, hidden = y.shape
    groups = y.view(tokens, hidden // 32, 32)
    amax = groups.abs().amax(-1)
    u = (amax * torch.tensor(1.0 / 6.0, dtype=torch.float32)).view(torch.int32).long()
    ex = torch.clamp(((u & 0x7FFFFFFF) + 0x7FFFFF) >> 23, max=0xFF)
    q = groups.double() * torch.exp2(127.0 - ex.double())[..., None]
    mag = q.abs()
    # The tie between code k and k + 1 goes to the even code.
    bounds = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
    code = torch.zeros_like(mag, dtype=torch.int64)
    for k, b in enumerate(bounds):
        code = code + ((mag > b) if k % 2 == 0 else (mag >= b)).long()
    code = code | ((q < 0).long() << 3)
    code = code.view(tokens, hidden)
    x_q = (code[:, 0::2] | (code[:, 1::2] << 4)).to(torch.uint8)
    return x_q, ex.to(torch.uint8)


def _shuffle_index(tokens, hidden):
    """The positions of the [tokens, hidden / 32] scale bytes in the shuffled layout
    (mx_scale_shuffle_idx of csrc/include/mx_quant_utils.h)."""
    x = torch.arange(tokens, device="cpu")[:, None]
    g = torch.arange(hidden // 32, device="cpu")[None, :]
    scn = (hidden // 32 + 7) // 8 * 8
    return (
        (x // 32) * scn * 32
        + (g // 8) * 256
        + (g % 4) * 64
        + (x % 16) * 4
        + ((g % 8) // 4) * 2
        + (x % 32) // 16
    )


def _fp4_values(b):
    """The signed e2m1 grid index of the two nibbles of each byte, with -0 as 0."""
    nib = torch.stack([b.long() & 0xF, b.long() >> 4], -1)
    idx = nib & 7
    return torch.where(nib >> 3 == 1, -idx, idx)


def _diff(outs, refs):
    """A message for each output that is not close to the reference. An e2m1 or bf16
    value can be one step from the reference, in 1 of 10,000 values (at least 8). The
    scale bytes must be equal."""
    x_q, x_s, res_out = (o.cpu() for o in outs)
    r_q, r_s, r_res = refs
    tokens, hidden = res_out.shape
    if tokens >= 32:
        x_s = x_s.view(torch.uint8).flatten()[_shuffle_index(tokens, hidden)]
    msgs = []
    checks = (
        ("x_q", (_fp4_values(x_q.view(torch.uint8)) - _fp4_values(r_q)).abs(), 1),
        ("x_scale", (x_s.view(torch.uint8).int() - r_s.int()).abs(), 0),
        (
            "residual_out",
            (res_out.view(torch.int16).int() - r_res.view(torch.int16).int()).abs(),
            1,
        ),
    )
    for name, steps, limit in checks:
        n, worst = int((steps > 0).sum()), int(steps.max())
        if worst > limit or n > max(8, steps.numel() // 10000):
            msgs.append(f"{name}: {n} values differ, by up to {worst} steps")
    return msgs


def generate_all_reduce_rmsnorm_mxfp4_inputs(tokens, hidden, gemma, seed, rank, device):
    """x of this rank, and the residual and norm weight of all ranks (bf16). The test
    and the benchmark use these inputs. With more than 2 tokens, row 1 is 0."""
    gen = torch.Generator(device=device).manual_seed(1000 * seed + rank)
    x = torch.randn(
        (tokens, hidden), generator=gen, dtype=torch.float32, device=device
    ).to(torch.bfloat16)
    gen.manual_seed(1000 * seed + 999)
    residual = torch.randn(
        (tokens, hidden), generator=gen, dtype=torch.float32, device=device
    ).to(torch.bfloat16)
    weight = 0.1 * torch.randn(
        (hidden,), generator=gen, dtype=torch.float32, device=device
    )
    weight = (weight if gemma else weight + 1.0).to(torch.bfloat16)
    if tokens > 2:  # a zero row: all-zero groups, rstd = 1 / sqrt(eps)
        x[1] = 0
        residual[1] = 0
    return x, residual, weight


def _inputs(tokens, hidden, gemma, seed, rank, device, group):
    """The inputs of this rank and the reference."""
    x, residual, weight = generate_all_reduce_rmsnorm_mxfp4_inputs(
        tokens, hidden, gemma, seed, rank, device
    )
    parts = [torch.empty_like(x) for _ in range(dist.get_world_size(group))]
    dist.all_gather(parts, x, group=group)
    ref = _reference([p.cpu() for p in parts], residual.cpu(), weight.cpu(), EPS, gemma)
    return x, residual, weight, ref


def _check_shape(rank, device, tp, hidden, gemma, token_counts, graph, failures):
    group = tp.device_group
    comm = AllReduceRmsnormMxfp4(tp.cpu_group, max(token_counts), hidden)
    tag = f"world {comm.world} rank {rank} hidden {hidden}"
    try:
        for i, tokens in enumerate(token_counts):
            data = [
                _inputs(tokens, hidden, gemma, 2 * i + j, rank, device, group)
                for j in range(2)
            ]
            # 2 launches back to back, with no barrier between them.
            torch.cuda.synchronize()
            dist.barrier(group=tp.cpu_group)
            outs = [
                fused_all_reduce_rmsnorm_mxfp4(x, r, w, EPS, comm, gemma=gemma)
                for x, r, w, _ in data
            ]
            for j, (out, d) in enumerate(zip(outs, data)):
                for msg in _diff(out, d[3]):
                    failures.append(f"{tag} tokens {tokens} launch {j}: {msg}")
        if graph:
            _check_graph(rank, device, tp, comm, gemma, token_counts, failures)
        if comm.error() != [0, 0, 0, 0]:
            failures.append(f"{tag}: error {comm.error()}")
    finally:
        comm.close()


def _check_graph(rank, device, tp, comm, gemma, token_counts, failures):
    """3 launches of mixed sizes in a HIP graph, replayed 3 times on new data."""
    hidden = comm.hidden
    sizes = [token_counts[-1], token_counts[0], token_counts[len(token_counts) // 2]]
    data = [
        [
            _inputs(t, hidden, gemma, 100 + 3 * rep + k, rank, device, tp.device_group)
            for k, t in enumerate(sizes)
        ]
        for rep in range(3)
    ]
    static = [tuple(t.clone() for t in d[:3]) for d in data[0]]
    torch.cuda.synchronize()
    dist.barrier(group=tp.cpu_group)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outs = [
            fused_all_reduce_rmsnorm_mxfp4(x, r, w, EPS, comm, gemma=gemma)
            for x, r, w in static
        ]
    for rep in range(3):
        for st, d in zip(static, data[rep]):
            for t, new in zip(st, d[:3]):
                t.copy_(new)
        torch.cuda.synchronize()
        dist.barrier(group=tp.cpu_group)
        graph.replay()
        for k, (out, d) in enumerate(zip(outs, data[rep])):
            for msg in _diff(out, d[3]):
                failures.append(
                    f"world {comm.world} rank {rank} hidden {hidden}: graph replay {rep}"
                    f" launch {k}: {msg}"
                )


def _check_sentinel(rank, device, tp, failures):
    """A 0xFFFF (NaN) value in x must not look like an empty slot: no wait times
    out, and the other rows are correct."""
    hidden, tokens = SHAPES[0][0], 5
    x, residual, weight, ref = _inputs(
        tokens, hidden, False, 7, rank, device, tp.device_group
    )
    x.view(torch.int16)[tokens - 1, 5] = -1  # 0xFFFF
    comm = AllReduceRmsnormMxfp4(tp.cpu_group, MAX_TOKENS, hidden)
    try:
        torch.cuda.synchronize()
        dist.barrier(group=tp.cpu_group)
        out = fused_all_reduce_rmsnorm_mxfp4(x, residual, weight, EPS, comm)
        msgs = _diff([o[: tokens - 1] for o in out], [r[: tokens - 1] for r in ref])
        if msgs or comm.error() != [0, 0, 0, 0]:
            failures.append(f"rank {rank}: 0xFFFF data: {msgs}, error {comm.error()}")
    finally:
        comm.close()


def _check_timeout(rank, device, tp, failures):
    """The last rank skips a launch. The other ranks must stop at the time limit and
    write the error record of each rank. After reset, a launch is correct again."""
    hidden, tokens = SHAPES[0][0], 32
    x, residual, weight, ref = _inputs(
        tokens, hidden, False, 9, rank, device, tp.device_group
    )
    comm = AllReduceRmsnormMxfp4(tp.cpu_group, MAX_TOKENS, hidden)
    limit = comm.timeout_us
    try:
        torch.cuda.synchronize()
        dist.barrier(group=tp.cpu_group)
        comm.timeout_us = 50_000  # 50 ms for the launch that the last rank skips
        if rank != comm.world - 1:
            fused_all_reduce_rmsnorm_mxfp4(x, residual, weight, EPS, comm)
        torch.cuda.synchronize()
        dist.barrier(group=tp.cpu_group)  # the other ranks stopped
        record = comm.error()
        if record[0] != 1 or record[3] not in (1, 2, 3):
            failures.append(f"rank {rank}: error record {record} after a time-out")
        # The launch after reset has the default limit: a rank that starts late must
        # not stop the others.
        comm.timeout_us = limit
        comm.reset()
        out = fused_all_reduce_rmsnorm_mxfp4(x, residual, weight, EPS, comm)
        msgs = _diff(out, ref)
        if msgs or comm.error() != [0, 0, 0, 0]:
            failures.append(f"rank {rank}: launch after reset: {msgs}, {comm.error()}")
    finally:
        comm.close()


def _worker(rank, world_size, init_method):
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    aiter.init_dist_env(world_size, rank, distributed_init_method=init_method)
    tp = get_tp_group()
    failures = []
    # 8 ranks run only the first 2 shapes (hidden 16384 and 8192) and the checks that
    # launch their kernels. Each other kernel variant compiles on all 8 ranks, which
    # takes most of the CI time. 2 and 4 ranks run all checks.
    full = world_size < 8
    try:
        for i, (hidden, gemma, token_counts) in enumerate(
            SHAPES if full else SHAPES[:2]
        ):
            _check_shape(
                rank, device, tp, hidden, gemma, token_counts, i == 0, failures
            )
        _check_sentinel(rank, device, tp, failures)
        _check_timeout(rank, device, tp, failures)
        return failures
    finally:
        aiter.destroy_dist_env()


@pytest.mark.parametrize("world_size", WORLD_SIZES)
def test_all_reduce_rmsnorm_mxfp4(world_size):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"needs {world_size} GPUs")
    ensure_spawn_method()
    init_method = get_distributed_init_method(get_ip(), get_open_port())
    with mp.Pool(processes=world_size) as pool:
        results = [
            pool.apply_async(_worker, (rank, world_size, init_method))
            for rank in range(world_size)
        ]
        failures = [f for r in results for f in r.get(timeout=1800)]
    assert not failures, "\n".join(failures)


if __name__ == "__main__":  # CI runs the multi-GPU tests as scripts
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-t",
        "--world-size",
        type=int,
        nargs="+",
        default=[w for w in WORLD_SIZES if w <= torch.cuda.device_count()],
        choices=WORLD_SIZES,
    )
    args = parser.parse_args()
    if SKIP or not args.world_size:
        logger.warning("test_all_reduce_rmsnorm_mxfp4 skipped: needs gfx950 GPUs")
    for world_size in [] if SKIP else args.world_size:
        test_all_reduce_rmsnorm_mxfp4(world_size)
        logger.info("test_all_reduce_rmsnorm_mxfp4: world size %d passed", world_size)
