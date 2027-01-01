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

The MXFP8 output (``allreduce_rmsnorm_mxfp8``) is checked against the bf16 launch of
the same inputs followed by ``per_1x32_mx_quant_hip``: E4M3 codes, E8M0 scales and
``residual_out`` byte for byte, on every tier.

The gated-residual epilogue (hidden 8192, ``AITER_FLY_AR_PULL_GATED_RESIDUAL=1``)
is checked on its tier edges (1, 192, 193, 512 rows) and back-to-back in one graph.
Outputs are compared across ranks bit for bit; against the torch reference they use
rtol 1e-4 / atol 1e-5 for the fp32 residual gate and rtol 2e-2 / atol 1e-3 for the
bf16 weighted norm, as the kernel's ``fmath.rsqrt`` and fp32 reduction order differ.

    python3 op_tests/multigpu_tests/test_flydsl_pull_allreduce_rmsnorm.py
"""

import hashlib
import os
import sys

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


def _worker_mxfp8(rank, port):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)
    group = dist.group.WORLD
    from aiter import dtypes
    from aiter.ops.flydsl.quick_allreduce import FlyQuickAllReduceRMSNorm
    from aiter.ops.quant import per_1x32_mx_quant_hip
    from aiter.test_common import checkAllclose

    eng = FlyQuickAllReduceRMSNorm(
        group=group, device=device, rank=rank, world_size=WORLD, algorithm="pull"
    )
    eng.preload(HIDDEN, mxfp8=True)
    weight = (
        (torch.randn(HIDDEN, generator=torch.Generator().manual_seed(7)) * 0.3)
        .to(torch.bfloat16)
        .to(device)
    )
    x = _data(8, 1, rank, device)
    r = _data(8, 2, rank, device)
    # outside a registered capture the MXFP8 call is declined too
    assert not eng.accepts(x, r, weight, gemma_norm=True, mxfp8=True)
    with pytest.raises(ValueError):
        eng.allreduce_rmsnorm_mxfp8(x, r, weight, EPS)

    graphs = []
    with eng.capture():
        for rows in ROWS:
            x = _data(rows, 1, rank, device)
            r = _data(rows, 2, rank, device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                assert eng.accepts(x, r, weight, gemma_norm=True, mxfp8=True)
                mx = eng.allreduce_rmsnorm_mxfp8(x, r, weight, EPS)
                out, res = eng.allreduce_rmsnorm(x, r, weight, EPS, gemma_norm=True)
                q, s = per_1x32_mx_quant_hip(
                    out, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
                )
            graphs.append((rows, x, r, graph, mx, (q, s, res)))

    if os.environ.get("AITER_PULL_MXFP8_PERF") == "1":
        # graph-replay time of the fused launch against bf16 + per_1x32_mx_quant_hip
        # (rank 0 reports; every rank replays together)
        timed = []
        with eng.capture():
            for rows in ROWS:
                x = _data(rows, 3, rank, device)
                r = _data(rows, 4, rank, device)
                fused, split = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
                with torch.cuda.graph(fused):
                    for _ in range(ITERS):
                        eng.allreduce_rmsnorm_mxfp8(x, r, weight, EPS)
                with torch.cuda.graph(split):
                    for _ in range(ITERS):
                        out, _res = eng.allreduce_rmsnorm(
                            x, r, weight, EPS, gemma_norm=True
                        )
                        per_1x32_mx_quant_hip(
                            out, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
                        )
                # the registered inputs must outlive the capture's registration
                timed.append((rows, fused, split, x, r))
        table = []
        for rows, fused, split, _x, _r in timed:
            us = []
            for graph in (fused, split, fused, split):
                torch.cuda.synchronize()
                dist.barrier(group)
                t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(True)
                t0.record()
                graph.replay()
                t1.record()
                t1.synchronize()
                us.append(t0.elapsed_time(t1) * 1e3 / ITERS)
            table.append((rows, min(us[0], us[2]), min(us[1], us[3])))
        if rank == 0:
            print(
                "\n| rows | MXFP8 fused us | bf16 + per_1x32_mx_quant_hip us |\n|---|---|---|"
            )
            for rows, f, sp in table:
                print(f"| {rows} | {f:.1f} | {sp:.1f} |")

    bad = []
    for rows, x, r, graph, mx, ref in graphs:
        for it in range(3):
            x.copy_(_data(rows, 10 + it, rank, device))
            r.copy_(_data(rows, 20 + it, rank, device))
            torch.cuda.synchronize()
            dist.barrier(group)
            graph.replay()
            torch.cuda.synchronize()
            for name, got, want in zip(("codes", "scales", "residual_out"), mx, ref):
                # the bytes, exactly: uint8 views as fp32, zero tolerance
                err = checkAllclose(
                    got.view(torch.uint8).float(),
                    want.view(torch.uint8).float(),
                    rtol=0,
                    atol=0,
                    tol_err_ratio=0,
                    msg=f"rank {rank} rows {rows} replay {it} {name}",
                    printLog=False,
                )
                if err:
                    bad.append((rows, it, name, err))
        assert mx[0].dtype == dtypes.fp8 and mx[0].shape == (rows, HIDDEN)
        assert mx[1].dtype == dtypes.fp8_e8m0 and mx[1].shape == (rows, HIDDEN // 32)
    eng.close()
    dist.barrier(group)
    dist.destroy_process_group()
    assert not bad, f"rank {rank}: (rows, replay, output, mismatch ratio) {bad}"


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < WORLD,
    reason="the pull all-reduce check needs 4 gfx950 GPUs",
)
def test_pull_allreduce_rmsnorm_mxfp8_tp4():
    """The MXFP8 output of every tier: the bytes of the bf16 launch then
    ``per_1x32_mx_quant_hip``."""
    from aiter.jit.utils.chip_info import get_gfx_runtime

    if get_gfx_runtime() != "gfx950":
        pytest.skip("the pull schedule needs gfx950")
    mp.spawn(_worker_mxfp8, args=(29500 + os.getpid() % 200,), nprocs=WORLD)


GATED_HIDDEN = 8192
GATED_EPS1 = 0.5
GATED_EPS2 = 0.05
GATED_ROWS = (1, 192, 193, 512)
GATED_BACK_TO_BACK = (8, 256, 8, 512, 193, 1)


def _gated_reference(xs, residual, alpha, beta, w2):
    total = xs[0].float()
    for r in range(1, WORLD):
        total = total + xs[r].float()
    xb = total.to(torch.bfloat16).float()
    inv1 = torch.rsqrt((xb * xb).mean(-1, keepdim=True) + GATED_EPS1)
    s2 = alpha * residual + beta * (xb * inv1)
    inv2 = torch.rsqrt((s2 * s2).mean(-1, keepdim=True) + GATED_EPS2)
    out2 = ((s2 * inv2) * w2.float()).to(torch.bfloat16)
    return s2, out2


def _gated_x(rows, seed, rank, device):
    g = torch.Generator(device="cpu").manual_seed(seed * 100003 + rank * 131 + rows)
    return (
        (torch.randn(rows, GATED_HIDDEN, generator=g) * 2.0)
        .to(torch.bfloat16)
        .to(device)
    )


def _gated_shared(rows, device, seed=2026):
    g = torch.Generator(device="cpu").manual_seed(seed + rows)
    residual = torch.randn(rows, GATED_HIDDEN, generator=g).to(torch.float32).to(device)
    alpha = (
        (torch.randn(GATED_HIDDEN, generator=g) * 0.5 + 1.0)
        .to(torch.float32)
        .to(device)
    )
    beta = (torch.randn(GATED_HIDDEN, generator=g) * 0.5).to(torch.float32).to(device)
    w2 = (torch.randn(GATED_HIDDEN, generator=g) * 0.3).to(torch.bfloat16).to(device)
    return residual, alpha, beta, w2


def _gated_digests(t):
    view = t.cpu().view(torch.int16 if t.dtype is torch.bfloat16 else torch.int32)
    return hashlib.sha256(view.numpy().tobytes()).hexdigest()


def _check_gated(rank, group, xs, out_residual, out_norm, shared, bad, tag):
    from aiter.test_common import checkAllclose

    residual, alpha, beta, w2 = shared
    ref_residual, ref_norm = _gated_reference(
        [x.to(out_residual.device) for x in xs], residual, alpha, beta, w2
    )
    for name, got, want, rtol, atol in (
        ("out_residual", out_residual, ref_residual, 1e-4, 1e-5),
        ("out_norm", out_norm.float(), ref_norm.float(), 2e-2, 1e-3),
    ):
        err = checkAllclose(
            got,
            want,
            rtol=rtol,
            atol=atol,
            tol_err_ratio=0,
            msg=f"rank {rank} {tag} {name}",
            printLog=False,
        )
        if err:
            bad.append((tag, name, err))
    digests = [None] * WORLD
    dist.all_gather_object(
        digests, (_gated_digests(out_residual), _gated_digests(out_norm)), group=group
    )
    if len(set(digests)) != 1:
        bad.append((tag, "outputs differ across ranks"))


def _worker_gated_residual(rank, port):
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        AITER_FLY_AR="1",
        AITER_FLY_AR_PULL_GATED_RESIDUAL="1",
    )
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)
    group = dist.group.WORLD
    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce

    ca = CustomAllreduce(group, device)
    assert not ca.disabled, "custom allreduce is required"
    assert getattr(ca, "_fly_pull", None) is not None, "pull engine is required"
    assert ca._register_for_capturing_init, "registered capture path is required"
    engine = ca._fly_pull._engine._registered_engine
    assert engine.gated_residual_enabled, "gated-residual epilogue is required"

    x = _gated_x(8, 1, rank, device)
    shared = _gated_shared(8, device)
    assert not ca.should_fly_pull_gated_residual_rmsnorm(x, *shared)
    with pytest.raises(ValueError, match="gated-residual"):
        ca.fly_pull_gated_residual_rmsnorm(x, *shared, GATED_EPS1, GATED_EPS2)

    bad, graphs = [], []
    with ca.capture():
        for rows in GATED_ROWS:
            x = _gated_x(rows, 1, rank, device)
            shared = _gated_shared(rows, device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                assert ca.should_fly_pull_gated_residual_rmsnorm(x, *shared)
                out_residual, out_norm = ca.fly_pull_gated_residual_rmsnorm(
                    x, *shared, GATED_EPS1, GATED_EPS2
                )
            graphs.append((rows, x, shared, graph, out_residual, out_norm))
    assert engine._filled == len(GATED_ROWS)
    for rows, x, shared, graph, out_residual, out_norm in graphs:
        x.copy_(_gated_x(rows, 10, rank, device))
        torch.cuda.synchronize()
        dist.barrier(group)
        graph.replay()
        torch.cuda.synchronize()
        xs = [None] * WORLD
        dist.all_gather_object(xs, x.cpu(), group=group)
        _check_gated(
            rank, group, xs, out_residual, out_norm, shared, bad, f"rows={rows}"
        )

    inputs, calls = [], []
    with ca.capture():
        for i, rows in enumerate(GATED_BACK_TO_BACK):
            x = _gated_x(rows, 300 + i, rank, device)
            shared = _gated_shared(rows, device, seed=2026 + i)
            inputs.append((x, *shared))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for x, residual, alpha, beta, w2 in inputs:
                assert ca.should_fly_pull_gated_residual_rmsnorm(
                    x, residual, alpha, beta, w2
                )
                calls.append(
                    ca.fly_pull_gated_residual_rmsnorm(
                        x, residual, alpha, beta, w2, GATED_EPS1, GATED_EPS2
                    )
                )
    for i, (x, *_) in enumerate(inputs):
        x.copy_(_gated_x(x.shape[0], 400 + i, rank, device))
    torch.cuda.synchronize()
    dist.barrier(group)
    graph.replay()
    torch.cuda.synchronize()
    for i, ((x, *shared), (out_residual, out_norm)) in enumerate(zip(inputs, calls)):
        xs = [None] * WORLD
        dist.all_gather_object(xs, x.cpu(), group=group)
        _check_gated(
            rank,
            group,
            xs,
            out_residual,
            out_norm,
            shared,
            bad,
            f"back-to-back[{i}]",
        )

    ca.close()
    dist.barrier(group)
    dist.destroy_process_group()
    assert not bad, f"rank {rank}: gated-residual parity failures {bad}"


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < WORLD,
    reason="the pull all-reduce check needs 4 gfx950 GPUs",
)
def test_pull_allreduce_rmsnorm_gated_residual_tp4():
    """The hidden-8192 gated-residual epilogue through ``CustomAllreduce``:
    the tier edges and a back-to-back graph crossing the tier edge."""
    from aiter.dist.device_communicators.custom_all_reduce import (
        _expandable_segments_enabled,
    )
    from aiter.jit.utils.chip_info import get_gfx_runtime

    if get_gfx_runtime() != "gfx950":
        pytest.skip("the pull schedule needs gfx950")
    if _expandable_segments_enabled():
        pytest.skip("expandable_segments forces the copy-in capture path")
    mp.spawn(_worker_gated_residual, args=(29600 + os.getpid() % 200,), nprocs=WORLD)


if __name__ == "__main__":
    # --perf: the MXFP8 test also prints its graph-replay table (fused launch vs
    # bf16 pull + per_1x32_mx_quant_hip, every rank replaying together)
    if "--perf" in sys.argv:
        sys.argv.remove("--perf")
        os.environ["AITER_PULL_MXFP8_PERF"] = "1"
    raise SystemExit(pytest.main([__file__, "-v", "-s", *sys.argv[1:]]))
