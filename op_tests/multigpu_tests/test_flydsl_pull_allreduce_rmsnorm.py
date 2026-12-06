# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""TP4 check of the ``pull`` schedule of ``FlyQuickAllReduceRMSNorm``: exact bf16
all-reduce + residual add + Gemma RMSNorm on graph-registered inputs (hidden 6144).

Every tier (one-shot with acks, one-row pull with block / wave hand-offs, streamed
pull at R2 and R4) is captured into a CUDA graph and replayed on fresh inputs. The
reference is the two-stage all-reduce of AITER in fp32 (the rows of chunk ``c`` are
summed by rank ``c`` in the order ``c, c + 1, c + 2, c + 3``, one bf16 rounding), then
the residual add and the Gemma norm ``y = s * rstd * (1 + w)``:

* ``residual_out`` is compared bit for bit;
* ``out`` may differ by one bf16 ulp where the fp32 sum of squares of the kernel
  (Triton's ``tl.sum`` order) and the reference round differently.

``test_pull_allreduce_rmsnorm_recapture_tp4`` re-captures on one engine with
``release_graph_buffers()`` between the rounds (see the comment above it).

    python3 op_tests/multigpu_tests/test_flydsl_pull_allreduce_rmsnorm.py
"""

import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

WORLD = 4
HIDDEN = 6144
EPS = 1e-6
ITERS = 50  # graph replays per timing
# One row count per tier edge: one-shot (<= 11), pull (12-256; block / wave hand-offs
# below / above 37 and 96), streamed (257-512 at R2, 513-1024 at R4).
ROWS = (
    1,
    8,
    11,
    12,
    36,
    37,
    96,
    97,
    256,
    257,
    287,
    288,
    384,
    480,
    512,
    513,
    640,
    768,
    1024,
)


def _reference(xs, residual, weight, eps):
    """fp32 two-stage all-reduce + residual add + Gemma RMSNorm of the ranks' ``xs``."""
    rows = residual.shape[0]
    q = -(-rows // WORLD)
    reduced = torch.empty(rows, HIDDEN, dtype=torch.float32, device=residual.device)
    for c in range(WORLD):
        lo, hi = c * q, min(rows, (c + 1) * q)
        if lo >= hi:
            continue
        acc = xs[c][lo:hi].float()
        for k in range(1, WORLD):
            acc = acc + xs[(c + k) % WORLD][lo:hi].float()
        reduced[lo:hi] = acc
    s = reduced.to(torch.bfloat16).float() + residual.float()
    res_out = s.to(torch.bfloat16)
    rstd = torch.rsqrt((s * s).sum(-1, keepdim=True) / HIDDEN + eps)
    out = (s * rstd * (weight.float() + 1.0)).to(torch.bfloat16)
    return out, res_out


def _data(rows, seed, rank, device):
    g = torch.Generator(device="cpu").manual_seed(seed * 100003 + rank * 131 + rows)
    return (torch.randn(rows, HIDDEN, generator=g) * 2.0).to(torch.bfloat16).to(device)


def _worker(rank, port):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)
    group = dist.group.WORLD
    from aiter.ops.flydsl.quick_allreduce import FlyQuickAllReduceRMSNorm

    eng = FlyQuickAllReduceRMSNorm(
        group=group, device=device, rank=rank, world_size=WORLD, algorithm="pull"
    )
    assert (eng.rs_codec, eng.ag_codec) == ("bf16", "bf16")
    assert eng.supports_hidden(HIDDEN) and not eng.supports_hidden(4096)
    eng.preload(HIDDEN)
    weight = (
        (torch.randn(HIDDEN, generator=torch.Generator().manual_seed(7)) * 0.3)
        .to(torch.bfloat16)
        .to(device)
    )

    # outside a registered capture the call is declined, not guessed
    x = _data(8, 1, rank, device)
    r = _data(8, 2, rank, device)
    assert not eng.accepts(x, r, weight, gemma_norm=True)
    with pytest.raises(ValueError):
        eng.allreduce_rmsnorm(x, r, weight, EPS, gemma_norm=True)
    with pytest.raises(ValueError, match="Gemma"):
        eng.allreduce_rmsnorm(x, r, weight, EPS, gemma_norm=False)

    graphs = []
    with eng.capture():
        for rows in ROWS:
            x = _data(rows, 1, rank, device)
            r = _data(rows, 2, rank, device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                # served only while a graph is being captured
                assert eng.accepts(x, r, weight, gemma_norm=True)
                assert not eng.accepts(x, r, weight, gemma_norm=False)
                out, res_out = eng.allreduce_rmsnorm(x, r, weight, EPS, gemma_norm=True)
            graphs.append((rows, x, r, graph, out, res_out))
        too_many = _data(1025, 1, rank, device)
        # destinations the kernels cannot write correctly are declined, not launched
        x8, r8 = _data(8, 1, rank, device), _data(8, 2, rank, device)
        other = torch.device("cuda", (rank + 1) % WORLD)
        cpu_out = torch.empty(8, HIDDEN, dtype=torch.bfloat16)
        far_out = torch.empty(8, HIDDEN, dtype=torch.bfloat16, device=other)
        same = torch.empty(8, HIDDEN, dtype=torch.bfloat16, device=device)
        a = torch.empty(2 * 8, HIDDEN, dtype=torch.bfloat16, device=device)
        lap_a, lap_b = a[:8], a[7:15]  # rows 7 of the two views are the same memory
        # rows=64 (pull tier) pair for the exact-alias check below; _data() uses torch.randn,
        # not capturable, so it is built here, before capture starts
        x64, r64 = _data(64, 11, rank, device), _data(64, 12, rank, device)
        with torch.cuda.graph(torch.cuda.CUDAGraph()):
            assert not eng.accepts(too_many, too_many, weight, gemma_norm=True)
            assert not eng.accepts(x8, r8, weight, out=cpu_out, gemma_norm=True)
            assert not eng.accepts(
                x8, r8, weight, residual_out=far_out, gemma_norm=True
            )
            assert not eng.accepts(
                x8, r8, weight, out=same, residual_out=same, gemma_norm=True
            )
            assert not eng.accepts(
                x8, r8, weight, out=lap_a, residual_out=lap_b, gemma_norm=True
            )
            assert eng.accepts(
                x8, r8, weight, out=a[:8], residual_out=a[8:16], gemma_norm=True
            )
            # residual_out shifted one row from residual_in (both contiguous, row 1..7 share
            # memory): declined, not only the out/residual_out pair above
            b = torch.empty(9, HIDDEN, dtype=torch.bfloat16, device=device)
            assert not eng.accepts(
                x8, b[:8], weight, residual_out=b[1:9], gemma_norm=True
            )
            # inp shifted one row from out: declined on the pull/stream tiers too, not only oneshot
            c = torch.empty(9, HIDDEN, dtype=torch.bfloat16, device=device)
            assert not eng.accepts(c[:8], r8, weight, out=c[1:9], gemma_norm=True)
            # out overlapping weight's storage (row 0 of a shared buffer): declined
            wbuf = torch.empty(9, HIDDEN, dtype=torch.bfloat16, device=device)
            assert not eng.accepts(x8, r8, wbuf[0], out=wbuf[0:8], gemma_norm=True)
            # out is exactly inp (identical tensor, same shape/stride): the one proven-safe
            # in-place mapping, accepted rather than declined as a false-positive overlap.
            # Rows=64 (pull tier): the oneshot tier declines any inp/out overlap, even exact,
            # because its acks require inp to stay unread-but-unmodified (see the oneshot-only
            # check below) -- that rule, not the general overlap check above, is what rows=8
            # (oneshot) would be exercising here instead.
            assert eng.accepts(x64, r64, weight, out=x64, gemma_norm=True)

    bad = []
    for rows, x, r, graph, out, res_out in graphs:
        for it in range(3):
            x.copy_(_data(rows, 10 + it, rank, device))
            r.copy_(_data(rows, 20 + it, rank, device))
            torch.cuda.synchronize()
            dist.barrier(group)
            graph.replay()
            torch.cuda.synchronize()
            # every rank's partials, to build the reference locally
            mine = x.cpu()
            allx = [None] * WORLD
            dist.all_gather_object(allx, mine, group=group)
            ref_out, ref_res = _reference([a.to(device) for a in allx], r, weight, EPS)
            d_res = (
                (res_out.view(torch.int16) != ref_res.view(torch.int16)).sum().item()
            )
            ulp = (out.view(torch.int16).int() - ref_out.view(torch.int16).int()).abs()
            if d_res or int(ulp.max()) > 1 or (ulp != 0).float().mean().item() > 1e-3:
                bad.append((rows, it, d_res, int(ulp.max()), (ulp != 0).sum().item()))
    # graph-replay time per tier edge (all ranks replay together; rank 0 reports)
    table = []
    for rows, x, r, graph, out, res_out in graphs:
        torch.cuda.synchronize()
        dist.barrier(group)
        t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(True)
        t0.record()
        for _ in range(ITERS):
            graph.replay()
        t1.record()
        t1.synchronize()
        table.append(
            (
                rows,
                eng._registered_engine.tier_name(rows),
                t0.elapsed_time(t1) * 1e3 / ITERS,
            )
        )
    if rank == 0:
        print("\n| rows | tier | graph replay us |\n|---|---|---|")
        for rows, tier, us in table:
            print(f"| {rows} | {tier} | {us:.1f} |")
    eng.close()
    dist.barrier(group)
    dist.destroy_process_group()
    assert (
        not bad
    ), f"rank {rank}: (rows, replay, residual_out mismatches, max ulp, out mismatches) {bad}"


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < WORLD,
    reason="the pull all-reduce check needs 4 gfx950 GPUs",
)
def test_pull_allreduce_rmsnorm_tp4():
    from aiter.jit.utils.chip_info import get_gfx_runtime

    if get_gfx_runtime() != "gfx950":
        pytest.skip("the pull schedule needs gfx950")
    mp.spawn(_worker, args=(29700 + os.getpid() % 200,), nprocs=WORLD)


# One graph of many back-to-back calls, crossing tier edges both ways (oneshot <-> pull <->
# stream): epoch/flag progression and reduced-slot reuse only show up across consecutive calls,
# which a one-call-per-graph capture (above) cannot exercise.
BACK_TO_BACK_ROWS = (8, 64, 8, 300, 600, 64, 11, 12)


def _worker_back_to_back(rank, port):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)
    group = dist.group.WORLD
    from aiter.ops.flydsl.quick_allreduce import FlyQuickAllReduceRMSNorm

    eng = FlyQuickAllReduceRMSNorm(
        group=group, device=device, rank=rank, world_size=WORLD, algorithm="pull"
    )
    eng.preload(HIDDEN)
    weight = (
        (torch.randn(HIDDEN, generator=torch.Generator().manual_seed(7)) * 0.3)
        .to(torch.bfloat16)
        .to(device)
    )

    # inputs are allocated before capture starts (capturing a CPU randn + H2D copy is itself
    # invalid: "operation not permitted when stream is capturing"); only the engine calls go
    # inside the graph, each on its own distinct pre-allocated buffer pair
    inputs = [
        (rows, _data(rows, 700 + i, rank, device), _data(rows, 800 + i, rank, device))
        for i, rows in enumerate(BACK_TO_BACK_ROWS)
    ]
    calls = []  # (rows, x, r, out, residual_out), one distinct buffer set per call
    graph = torch.cuda.CUDAGraph()
    with eng.capture(), torch.cuda.graph(graph):
        for rows, x, r in inputs:
            assert eng.accepts(x, r, weight, gemma_norm=True)
            out, res_out = eng.allreduce_rmsnorm(x, r, weight, EPS, gemma_norm=True)
            calls.append((rows, x, r, out, res_out))

    bad = []
    for it in range(3):
        for i, (rows, x, r, out, res_out) in enumerate(calls):
            x.copy_(_data(rows, 700 + i + it * 10000, rank, device))
            r.copy_(_data(rows, 800 + i + it * 10000, rank, device))
        torch.cuda.synchronize()
        dist.barrier(group)
        graph.replay()
        torch.cuda.synchronize()
        for i, (rows, x, r, out, res_out) in enumerate(calls):
            mine = x.cpu()
            allx = [None] * WORLD
            dist.all_gather_object(allx, mine, group=group)
            ref_out, ref_res = _reference([a.to(device) for a in allx], r, weight, EPS)
            d_res = (
                (res_out.view(torch.int16) != ref_res.view(torch.int16)).sum().item()
            )
            ulp = (out.view(torch.int16).int() - ref_out.view(torch.int16).int()).abs()
            if d_res or int(ulp.max()) > 1 or (ulp != 0).float().mean().item() > 1e-3:
                bad.append((it, i, rows, d_res, int(ulp.max())))
    eng.close()
    dist.barrier(group)
    dist.destroy_process_group()
    assert not bad, (
        f"rank {rank}: back-to-back calls in one graph, (round, call idx, rows, "
        f"residual_out mismatches, max ulp) {bad}"
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < WORLD,
    reason="the pull all-reduce check needs 4 gfx950 GPUs",
)
def test_pull_allreduce_rmsnorm_back_to_back_tp4():
    """Many pull calls of mixed row counts (crossing tier edges) inside a single captured
    graph, replayed on fresh inputs: the gap the P2 review (#8574) found in the one-call-
    per-graph test above. Does not go through CudaCommunicator.fused_allreduce_rmsnorm /
    CustomAllreduce.capture() (that dispatch route is covered only by
    bench_fused_ar_rms_gemma.py, which does not assert correctness)."""
    from aiter.jit.utils.chip_info import get_gfx_runtime

    if get_gfx_runtime() != "gfx950":
        pytest.skip("the pull schedule needs gfx950")
    mp.spawn(_worker_back_to_back, args=(29900 + os.getpid() % 200,), nprocs=WORLD)


# Several capture rounds on one engine, as an engine that re-captures without a restart runs
# them (an online tuning loop; CustomAllreduce.release_graph_buffers() forwards here):
# capture -> replay -> destroy the graph -> release_graph_buffers() -> capture again. The
# release unmaps the peers' inputs and restarts the address table at row 0, and keeps the flag
# buffers and the call counts (PullAllReduceRMSNorm.release_graph_buffers says why). Each round
# checks that:
#   * every replay is exact, although its calls reuse table rows an earlier round filled with
#     other inputs (the row order rotates, so row 0 serves another tier each round);
#   * the release empties the table bookkeeping and the peer mappings, leaves the call counts
#     as they were, and the counts are identical on every rank (a wait compares a peer's flag
#     word with this rank's count, so they must move in step);
#   * free memory stays flat: each round's inputs are fresh allocations, which the peers would
#     keep pinned through their mappings without the release.
RECAPTURE_ROUNDS = 4
RECAPTURE_ROWS = (8, 64, 300, 600, 11, 12)  # one-shot, pull and streamed, both edges
RECAPTURE_LEAK_TOL_MIB = 4


def _recapture_round(eng, weight, rnd, rank, device, group):
    """One capture round; returns its mismatches. The round's graph is destroyed and all its
    tensors are dropped on return, so the caller can release their registrations."""
    k = rnd % len(RECAPTURE_ROWS)
    order = RECAPTURE_ROWS[k:] + RECAPTURE_ROWS[:k]
    seed = 1000 * (rnd + 1)
    inputs = [
        (
            rows,
            _data(rows, seed + i, rank, device),
            _data(rows, seed + 50 + i, rank, device),
        )
        for i, rows in enumerate(order)
    ]
    pull = eng._registered_engine
    calls = []
    graph = torch.cuda.CUDAGraph()
    with eng.capture(), torch.cuda.graph(graph):
        for rows, x, r in inputs:
            assert eng.accepts(x, r, weight, gemma_norm=True)
            out, res_out = eng.allreduce_rmsnorm(x, r, weight, EPS, gemma_norm=True)
            calls.append((rows, x, r, out, res_out))
    # each round fills the table from row 0: the first on a new engine, the others after a release
    assert pull._filled == len(calls), (rnd, pull._filled, len(calls))
    assert pull._registry.opened, f"round {rnd}: the peers' inputs were not mapped"
    bad = []
    for it in range(2):
        for i, (rows, x, r, _, _) in enumerate(calls):
            x.copy_(_data(rows, seed + 100 * (it + 1) + i, rank, device))
            r.copy_(_data(rows, seed + 100 * (it + 1) + 50 + i, rank, device))
        torch.cuda.synchronize()
        dist.barrier(group)
        graph.replay()
        torch.cuda.synchronize()
        for i, (rows, x, r, out, res_out) in enumerate(calls):
            allx = [None] * WORLD
            dist.all_gather_object(allx, x.cpu(), group=group)
            ref_out, ref_res = _reference([a.to(device) for a in allx], r, weight, EPS)
            d_res = (
                (res_out.view(torch.int16) != ref_res.view(torch.int16)).sum().item()
            )
            ulp = (out.view(torch.int16).int() - ref_out.view(torch.int16).int()).abs()
            if d_res or int(ulp.max()) > 1 or (ulp != 0).float().mean().item() > 1e-3:
                bad.append((rnd, it, i, rows, d_res, int(ulp.max())))
    # the release contract: a graph captured before the release is destroyed first
    graph.reset()
    return bad


def _worker_recapture(rank, port):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)
    group = dist.group.WORLD
    from aiter.ops.flydsl.quick_allreduce import FlyQuickAllReduceRMSNorm

    eng = FlyQuickAllReduceRMSNorm(
        group=group, device=device, rank=rank, world_size=WORLD, algorithm="pull"
    )
    eng.preload(HIDDEN)
    pull = eng._registered_engine
    weight = (
        (torch.randn(HIDDEN, generator=torch.Generator().manual_seed(7)) * 0.3)
        .to(torch.bfloat16)
        .to(device)
    )

    bad, free = [], []
    for rnd in range(RECAPTURE_ROUNDS):
        bad += _recapture_round(eng, weight, rnd, rank, device, group)
        counts = pull._counts.clone()
        eng.release_graph_buffers()
        assert pull._filled == 0 and not pull._inputs, f"round {rnd}: rows not freed"
        assert not pull._registry.opened, f"round {rnd}: peer inputs still mapped"
        assert torch.equal(pull._counts, counts), f"round {rnd}: call counts changed"
        every = [None] * WORLD
        dist.all_gather_object(every, pull._counts.cpu(), group=group)
        assert all(
            torch.equal(c, every[0]) for c in every
        ), f"round {rnd}: the ranks' call counts differ"
        # a peer's allocation goes back to its GPU only once every rank has unmapped it
        dist.barrier(group)
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        free.append(torch.cuda.mem_get_info()[0])
    eng.release_graph_buffers()  # nothing registered: a no-op
    eng.close()
    eng.release_graph_buffers()  # after close: a no-op
    pull.release_graph_buffers()
    dist.barrier(group)
    dist.destroy_process_group()
    drop = [(free[0] - f) / 2**20 for f in free[1:]]
    if rank == 0:
        print(f"\nfree-memory drop since round 0 (MiB) by round: {drop}")
    assert not bad, (
        f"rank {rank}: re-capture, (round, replay, call idx, rows, "
        f"residual_out mismatches, max ulp) {bad}"
    )
    assert max(drop) < RECAPTURE_LEAK_TOL_MIB, (
        f"rank {rank}: free memory fell by {max(drop):.1f} MiB over "
        f"{RECAPTURE_ROUNDS - 1} released rounds (tolerance {RECAPTURE_LEAK_TOL_MIB} MiB)"
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < WORLD,
    reason="the pull all-reduce check needs 4 gfx950 GPUs",
)
def test_pull_allreduce_rmsnorm_recapture_tp4():
    """Capture rounds separated by release_graph_buffers() on one engine: exact replays
    on reused table rows, kept and identical call counts, no peer mapping left, flat
    free memory."""
    from aiter.jit.utils.chip_info import get_gfx_runtime

    if get_gfx_runtime() != "gfx950":
        pytest.skip("the pull schedule needs gfx950")
    mp.spawn(_worker_recapture, args=(30100 + os.getpid() % 200,), nprocs=WORLD)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
