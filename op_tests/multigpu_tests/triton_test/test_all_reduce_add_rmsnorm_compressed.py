# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Test exact and compressed TlLamport2RMSNorm accuracy on gfx950.

Use --full to add every row list and timeout recovery to the default single-group run.
"""

import argparse
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

# Direct script runs need the checkout root to import test utilities.
if not __package__:
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from aiter import logger
from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port
from aiter.ops.triton.utils._triton import arch_info
from aiter.test_common import add_multigpu_args, resolve_multigpu_args
from op_tests.multigpu_tests.flydsl_allreduce_bench import (
    close_rank_servers,
    rank_server,
)
from op_tests.triton_tests.utils.comms import ranks_differ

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
    """Return the decoded FP32 update and per-value FP8 scale."""
    f = v.float().flatten()
    n = f.numel()
    g = torch.nn.functional.pad(f, (0, (-n) % 128)).view(-1, 128)
    sc = g.abs().amax(1, keepdim=True) / 448.0
    sc = torch.where(sc > 0, sc, torch.ones_like(sc))
    q = (g / sc).clamp(-448, 448).to(torch.float8_e4m3fn).float() * sc
    return (
        q.flatten()[:n].view(v.shape),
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
        rows = [edge, 1, 2047, 4, 1024, 3, edge - 1, 256, 2048]
    else:
        # At hidden=512 each row fills one chunk. Vary the tail as the inbox rotates.
        rows = [edge + delta for delta in (-1, 0, 1, 10, 33, 1, 18, 1)]
    if max(rows) != op.max_rows:
        op = make_op(max(rows))
    return op, rows


def _check_nonfinite(op, rank, w, scale, failures):
    """Use exactly representable values to check exceptional lanes without a quantizer oracle."""
    rows = max(op.one_max + 1, op.q_min)
    expected = torch.ones((rows, H), dtype=torch.bfloat16, device=w.device)
    groups = expected[0].view(-1, 128)
    groups[0, 0] = float("inf")
    groups[1, 1] = -float("inf")
    bits = groups.view(torch.int16)
    bits[2, 2] = 0x7FC0
    bits[3, 3] = -64  # negative BF16 NaN (0xFFC0)
    bits[4, :4] = -64  # four NaNs share an FP8 payload word
    bits[5, :] = -64
    groups[6].zero_()
    groups[6, 0] = float("inf")
    # An outlier of 896 gives a scale of two. Ones and the outlier round-trip exactly.
    groups[1, 0] = 896
    groups[3, 127] = -896
    expected[1, 127] = 896
    expected[1, 128] = -896
    x = expected if rank == op.nGPU - 1 else torch.zeros_like(expected)
    residual = torch.zeros_like(expected)
    finite = expected.isfinite()
    for out_scale in (None, scale):
        out, res = op(x, residual, w, EPS, out_scale)
        if not torch.where(finite, res == expected, res.isnan()).all().item():
            failures.append(
                f"rank {rank}: incorrect non-finite residual or finite neighbor ({out.dtype})"
            )
        # RMSNorm propagates the NaN to the entire affected row only.
        y = out.float()
        if not (y[0].isnan().all() & y[1:].isfinite().all()).item():
            failures.append(
                f"rank {rank}: incorrect NaN propagation in {out.dtype} output"
            )
        if (
            out_scale is not None
            and not (out[0].view(torch.uint8) == 0x7F).all().item()
        ):
            failures.append(f"rank {rank}: noncanonical FP8 NaN output")
        if ranks_differ(out, res):
            failures.append(f"rank {rank}: non-finite case differs across ranks")


def _check_residual(op, rank, w, failures):
    """A large residual must not set the scale of a small update."""
    rows = max(op.one_max + 1, op.q_min)
    x = torch.full((rows, H), 1.0 / op.nGPU, dtype=torch.bfloat16, device=w.device)
    residual = torch.full_like(x, 128.0)
    residual[:, ::128] = 8192.0
    out, res = op(x, residual, w, EPS)
    if not torch.equal(res, (residual.float() + 1.0).bfloat16()):
        failures.append(f"rank {rank}: FP8 quantization changed the residual stream")
    if ranks_differ(out, res):
        failures.append(f"rank {rank}: residual add differs across ranks")
    out, res = op(x, None, w, EPS)
    if res is not None or not torch.equal(out, w.expand_as(out)):
        failures.append(f"rank {rank}: wrong normalization without a residual")


def _setup_rank(rank, tp, init_method):
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=tp)


def _teardown_rank(rank, tp):
    dist.destroy_process_group()


def _run(world, worker, timeout, **kwargs):
    server = rank_server(
        world,
        _setup_rank,
        _teardown_rank,
        lambda: get_distributed_init_method(get_ip(), get_open_port()),
    )
    results = server.run(worker, kwargs, timeout=timeout)
    failures = [failure for result in results for failure in result]
    assert not failures, "\n".join(failures[:20])


def teardown_module():
    problems = close_rank_servers()
    assert not problems, "\n".join(problems)


@contextmanager
def _registered(op):
    op.register(dist.group.WORLD)
    yield op
    # close() is collective. On exceptions the rank server terminates all peers.
    op.close()


def _worker(rank, tp, init_method, rows_idx, hidden):
    dev = torch.device("cuda", rank)
    op, rows_list = _make_case(rank, tp, hidden, rows_idx)
    with _registered(op):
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

        if rows_idx == 0:
            _check_nonfinite(op, rank, w, sc, failures)
            _check_residual(op, rank, w, failures)

        def inputs(rows, seed):
            g = torch.Generator(device=dev).manual_seed(seed)
            xs = [
                torch.randn(rows, hidden, generator=g, dtype=torch.bfloat16, device=dev)
                for _ in range(tp)
            ]
            # the same on every rank (same seed): the op requires a replicated
            # residual, as in tensor parallelism
            res = torch.randn(
                rows, hidden, generator=g, dtype=torch.bfloat16, device=dev
            )
            s = sum(t.float() for t in xs)
            mag = sum(t.float().abs() for t in xs) + res.float().abs()
            return xs[rank], res, s, mag

        def bad(rows, out, res_out, res, s, mag, quant):
            if op.compressed(rows):
                update, gsc = _qdq(s)
                ref = (update + res.float()).bfloat16().float()
                # Allow one FP8 step in the update and one BF16 step after the add.
                tol = 0.126 * update.abs() + gsc * 2.0**-9 + ref.abs() * 2.0**-7
                residual_errors = (res_out.float() - ref).abs() > tol
            else:
                # exact path: the kernel adds the ranks as a tree, not in rank
                # order; allow 1 ulp or the fp32 bound world * 2^-24 * sum |terms|
                v = (s + res.float()).to(torch.bfloat16)
                dr = (res_out.view(torch.int16).int() - v.view(torch.int16).int()).abs()
                residual_errors = (dr > 1) & (
                    (res_out.float() - v.float()).abs() > tp * 2.0**-24 * mag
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

        def check(tag, rows, o, case, quant):
            if bad(rows, *o, *case[1:], quant):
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
            for rows, o, case in zip(rows_list, outs, cases):
                check(f"eager {tag}", rows, o, case, quant)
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
                # Start the first FP8 gather with a late peer on the second replay.
                if rows_idx == 1 and seed == 200 and rank == tp - 1:
                    time.sleep(0.05)
                gr.replay()
                torch.cuda.synchronize()
                for rows, o, n in zip(rows_list, gouts, new):
                    check(f"graph {tag} seed {seed}", rows, o, n, quant)
            del gr
        if op.error() != [0, 0, 0, 0]:
            failures.append(f"rank {rank}: error record {op.error()}")
        dist.barrier()
        return failures


def _prime_missing_peer(op, site):
    """Supply only the skipped rank's writes before the target FP8 wait."""
    import ctypes

    from aiter.dist.device_communicators.custom_all_reduce import _loaded_hip_runtime

    # After reset all programs use round zero. Only write this rank's inbox.
    op.reset()
    last = op.nGPU - 1
    slot = op.qslot1

    def fill(start, words):
        assert 0 <= start < start + words <= op.qinbox_bytes // 4
        addr = ctypes.c_void_p(op._qbases[op.rank] + 4 * start)
        err = _loaded_hip_runtime().hipMemset(addr, 0, ctypes.c_size_t(4 * words))
        assert err == 0, f"hipMemset failed: {err}"

    # Empty scales stop the gather at site 2. Supply scales to reach site 3.
    fill(last * slot, slot)
    if site == 3:
        payload, scales = slot // 2, slot // 64
        base = 3 * op.nGPU * slot + last * (payload + scales)
        fill(base + payload, scales)
    torch.cuda.synchronize()


def _check_timeout(op, rows, site, w, failures, *, replay=False):
    """Skip one call on the last rank, then check the error record and recovery."""

    rank, world = op.rank, op.nGPU
    x = torch.ones(rows, H, dtype=torch.bfloat16, device=w.device)
    z = torch.zeros_like(x)  # residual_out = the sum
    # one call on all ranks first: the kernel is compiled before the missed
    # call, so compile time cannot pass the 0.5 s limit afterwards
    _, r = op(x, z, w, EPS)
    torch.cuda.synchronize()
    if not torch.equal(r, torch.full_like(x, float(world))):
        failures.append(f"rank {rank} rows {rows}: wrong sum before the missed call")
    if replay:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _, r = op(x, z, w, EPS)
    if site in (2, 3):
        _prime_missing_peer(op, site)
    dist.barrier()
    if rank != world - 1:
        t = time.perf_counter()
        if replay:
            graph.replay()
        else:
            op(x, z, w, EPS)
        torch.cuda.synchronize()
        if time.perf_counter() - t > 30:
            failures.append(
                f"rank {rank} rows {rows}: the timed-out call took more than 30 s"
            )
    dist.barrier()  # the last rank never called: the others timed out
    rec = op.error()
    if rec[0] != 1 or rec[1] == world - 1 or rec[3] != site:
        failures.append(
            f"rank {rank} rows {rows}: error record {rec}, expected [1, _, _, {site}]"
        )
    op.reset()
    if torch.count_nonzero(op.cnt).item():
        failures.append(
            f"rank {rank} rows {rows}: nonzero exact round counters after reset()"
        )
    if op.q_enabled and torch.count_nonzero(op.qcnt).item():
        failures.append(
            f"rank {rank} rows {rows}: nonzero FP8 round counters after reset()"
        )
    if op.error() != [0, 0, 0, 0]:
        failures.append(
            f"rank {rank} rows {rows}: error record {op.error()} after reset()"
        )
    x.fill_(rank + 1)
    if replay:
        graph.replay()
    else:
        _, r = op(x, z, w, EPS)
    torch.cuda.synchronize()
    if not torch.equal(r, torch.full_like(x, world * (world + 1) / 2)):
        failures.append(f"rank {rank} rows {rows}: wrong sum after reset()")
    if op.error() != [0, 0, 0, 0]:
        failures.append(f"rank {rank}: timeout on recovery after site {site}")
    dist.barrier()


def _timeout_worker(rank, tp, init_method):
    from aiter.ops.triton.comms.fused.all_reduce_add_rmsnorm import TlLamport2RMSNorm

    failures = []
    w = torch.ones(H, dtype=torch.bfloat16, device=torch.device("cuda", rank))
    op, (edge,) = _make_case(rank, tp, H, None, timeout_s=0.5)
    with _registered(op):
        _check_timeout(op, 1, 4, w, failures)  # one-shot
        _check_timeout(op, edge, 1, w, failures)  # FP8 reduce-scatter
        _check_timeout(op, edge, 2, w, failures)  # missing scales
        _check_timeout(op, edge, 3, w, failures, replay=True)  # missing payload

    # Check two-shot recovery with only the exact inbox registered.
    with _registered(TlLamport2RMSNorm(rank, tp, H, edge, timeout_s=0.5)) as exact:
        _check_timeout(exact, edge, 1, w, failures)
    return failures


def test_all_reduce_add_rmsnorm_compressed_timeout():
    if torch.cuda.device_count() < 4:
        pytest.skip("needs 4 GPUs")
    _run(4, _timeout_worker, timeout=600)


@pytest.mark.parametrize("world,rows_idx,hidden", CASES)
def test_all_reduce_add_rmsnorm_compressed(world, rows_idx, hidden):
    if torch.cuda.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    _run(world, _worker, timeout=1800, rows_idx=rows_idx, hidden=hidden)


def _main():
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


if __name__ == "__main__":
    try:
        _main()
    finally:
        teardown_module()
