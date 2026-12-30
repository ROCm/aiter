# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx1250 all-reduce: the Lamport one-shot and two-shot, the kernel the
production route runs, and how fast.

Each rank all-reduces its [m, n] tensor. Candidates:
  prod           tensor_model_parallel_all_reduce, the route production takes:
                 the Lamport one-shot (fp16/bf16) or two-shot (fp32 too) up to
                 tp x the Lamport cap, else up to the plain all-reduce cutoff the
                 LL one-shot or the barrier kernel, else RCCL
  lamport_1shot  CustomAllreduce.lamport_all_reduce: every rank pushes its whole
                 input to every peer (lamport_ar_1shot_gfx1250)
  lamport_2shot  CustomAllreduce.lamport_all_reduce(two_shot=True): a pushed
                 reduce-scatter, then a pushed all-gather (lamport_ar_2shot_gfx1250),
                 a lane all three steps of a pack; up to tp x the one-shot cap
  lamport_split  the same with split=True: the steps in wave groups
  car            CustomAllreduce.custom_all_reduce with the Lamport caps at 0,
                 the custom kernels without Lamport, called directly (so past the
                 plain all-reduce cutoff too): the LL one-shot up to 4 MiB, the
                 barrier kernel above (registered input in a graph); "car route"
                 is the kernel it launched
  rccl           dist.all_reduce, in place on its own buffer

Without Lamport, prod is car up to the plain all-reduce cutoff and rccl above.

Correctness: bit for bit against the rank-order fp32 sum, rounded once (two
NaNs count as equal); rccl sums in another order at TP4. A mixed sequence then
runs both Lamport all-reduces between the Lamport AR + add, AR + RMSNorm and
all-gather on the one shared inbox, with sizes that leave chunks short or
empty and two-shots above the one-shot cap, and a graph replayed with fresh
inputs.

Routing: "expect" restates the routing rules independently, "route" is the
kernel an eager prod call launched (profiled), "route ok" that every rank ran
what they give. The multi-tile checks read the captured HIP kernel and
grid directly and require headroom even when profiling is unavailable.

Timing: a CUDA graph of CALLS calls is replayed REPLAYS times; median per rank,
slowest rank reported. TB/s counts the input bytes.

Arguments
---------
gfx1250 only; other devices skip. The default run (no arguments)
takes ONE TP size, the largest of {2, 4} that fits (TP4 on 4+ GPUs), and bf16:
every -m x -n case and the mixed sequence at that size. ``--full`` runs all TP
sizes of {2, 4, 8} that fit, in bf16, fp16 and fp32. ``-t`` / ``-d`` name TP sizes
/ dtypes instead.

    python3 test_gfx1250_lamport_allreduce.py              # TP4, bf16
    python3 test_gfx1250_lamport_allreduce.py --full       # TP 2, 4, 8 x bf16, fp16, fp32
    python3 test_gfx1250_lamport_allreduce.py -t 2 -d fp32 --size 1m 8m
"""

import argparse
import contextlib
import itertools
import os
import re
import statistics
import sys
from multiprocessing import Pool, set_start_method
from unittest.mock import patch

import pandas as pd
import torch
import torch.distributed as dist
from lamport_first_use import (
    captured_kernel,
    check_launch,
    cpu_inputs,
    public_properties,
    sample_plan,
)

import aiter
from aiter.dist.communication_op import (
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
    tensor_model_parallel_all_reduce_add,
    tensor_model_parallel_fused_allreduce_rmsnorm,
)
from aiter.dist.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    ensure_model_parallel_initialized,
    get_tp_group,
    graph_capture,
    init_distributed_environment,
    set_custom_all_reduce,
)
from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.jit.utils.hip_runtime import load_hip_runtime
from aiter.test_common import add_multigpu_args, resolve_multigpu_args

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from test_ag_lamport import make_inputs as ag_inputs

SUPPORTED_GFX = ["gfx1250"]
CALLS = 50
REPLAYS = 20
# (m, n) of the mixed sequence: (1, 8) is one pack (TP4: three empty chunks),
# (3, 1000) and (7, 1000) leave the last chunk short
MIXED_AR = [(48, 7168), (1, 8), (3, 1000), (409, 5120), (7, 1000), (128, 7168)]
MIXED_ADD = [(8, 5120), (3, 1000)]
MIXED_RMS = [(4, 7168), (300, 4096)]
MIXED_AG = [((4, 64, 32), torch.int32, 0), ((48, 7168), torch.bfloat16, -1)]
GRAPH_AR = [(48, 7168, True), (7, 1000, False), (288, 5120, True), (1, 8, True)]
# restated from custom_all_reduce.py / custom_all_reduce_gfx1250.cuh
LAMPORT_1SHOT_MAX_BYTES = {2: 9 << 20, 4: 1280 << 10, 8: 768 << 10}
# fp32 takes the LL one-shot up to here instead, the two-shot above
LAMPORT_FP32_LL_MAX_BYTES = {2: 1 << 20, 4: 0, 8: 0}
# the two-shot is split in (lo, hi], fused elsewhere
LAMPORT_SPLIT_BYTES = {
    2: (2 << 20, 4 << 20),
    4: (4 << 20, 8 << 20),
    8: (0, 4 << 20),
}
LL_AR_MAX_BYTES = 4 << 20


def parse_size(s):
    """'1k' -> 1024, '2m' -> 2 MiB, '4096' -> 4096 bytes."""
    unit = {"k": 1 << 10, "m": 1 << 20}.get(s[-1].lower(), 1)
    return int(s[:-1] if unit > 1 else s) * unit


@contextlib.contextmanager
def lamport_off(ca):
    """The routes as they were before Lamport: the Lamport caps at 0, what
    AITER_CUSTOM_AR_LAMPORT_RMS_MAX_SIZE=0 sets."""
    caps = ca._lamport_max_bytes, ca._lamport_ar_max_bytes
    ca._lamport_max_bytes = ca._lamport_ar_max_bytes = 0
    try:
        yield
    finally:
        ca._lamport_max_bytes, ca._lamport_ar_max_bytes = caps


def expect_route(x, tp, cap, car_max, plain_max):
    """The all-reduce kernel the routing rules give, restated from where they
    live: CudaCommunicator.all_reduce, should_custom_plain_ar,
    select_lamport_ar (cap: the plain all-reduce's Lamport cap), then the C++
    allreduce (the LL one-shot up to 4 MiB, else the barrier kernel)."""
    nbytes = x.numel() * x.element_size()
    if nbytes % 16 != 0 or nbytes > car_max:
        return "rccl"
    if (
        x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and x.is_contiguous()
        and 0 < nbytes <= tp * cap
    ):
        one_shot_max = min(LAMPORT_1SHOT_MAX_BYTES.get(tp, cap), cap)
        if x.dtype == torch.float32:
            ll_max = LAMPORT_FP32_LL_MAX_BYTES.get(tp, one_shot_max)
            one_shot = None if nbytes <= min(ll_max, LL_AR_MAX_BYTES) else False
        else:
            one_shot = nbytes <= one_shot_max
        if one_shot is not None:
            if one_shot:
                return "1shot"
            lo, hi = LAMPORT_SPLIT_BYTES.get(tp, (0, 0))
            return "split" if lo < nbytes <= hi else "2shot"
    if nbytes > plain_max:
        return "rccl"
    return car_route(nbytes, tp)


def car_route(nbytes, tp):
    """The kernel the C++ allreduce picks without Lamport."""
    return "ll" if nbytes <= LL_AR_MAX_BYTES else "barrier"


def launched(fn):
    """The all-reduce kernel(s) one eager call of fn launched."""
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        fn()
        torch.cuda.synchronize()
    kernels = []
    for e in prof.events():
        if e.device_type != torch.autograd.DeviceType.CUDA:
            continue
        name = e.name
        if m := re.search(
            r"lamport_ar_2shot_gfx1250(?:_strided)?<[^>]*,\s*(\d+)\s*>", name
        ):
            # the last template argument is ROLES: 1 fused, 2 or 3 split
            k = "2shot" if m.group(1) == "1" else "split"
        elif m := re.search(r"lamport_ar_(1shot|2shot)_gfx1250", name):
            k = m.group(1)
        elif "ar_ll_gfx1250" in name:
            k = "ll"
        elif "ar_gfx1250_naive" in name:
            k = "barrier"
        elif (
            "nccl" in name.lower() or "meta::comms::" in name or name == "BatchStreamOp"
        ):
            k = "rccl"
        else:
            continue
        if k not in kernels:
            kernels.append(k)
    return "+".join(kernels) or "none"


def make_inputs(tp, rank, seed, m, n, dtype, nan=False):
    """This rank's input and the reference: the rank-order fp32 sum, rounded
    once."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    xs = torch.randn((tp, m, n), dtype=torch.float32, device="cuda", generator=g)
    xs = xs.to(dtype)
    if nan:
        # 0xffff is the inbox sentinel: it must not hang, its value is NaN
        xs[0].view(torch.int16)[m // 2, n // 3] = -1
    acc = xs[0].float()
    for r in range(1, tp):
        acc = acc + xs[r].float()
    return xs[rank].contiguous(), acc.to(dtype)


def bit_mismatch(a, b):
    """Elements whose bits differ; two NaNs count as equal."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return a.numel()
    t = {1: torch.uint8, 2: torch.int16, 4: torch.int32}[a.element_size()]
    same = (a.view(t) == b.view(t)) | (torch.isnan(a) & torch.isnan(b))
    return int((~same).sum().item())


def time_graph(fn):
    """Per-call us of fn: CALLS calls in one graph, median of REPLAYS replays."""
    graph = torch.cuda.CUDAGraph()
    with graph_capture() as gc:
        fn()  # warm up on the capture stream
        with torch.cuda.graph(graph, stream=gc.stream):
            for _ in range(CALLS):
                fn()
    torch.cuda.synchronize()
    get_tp_group().barrier()
    graph.replay()  # align the ranks
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(REPLAYS)
    ]
    for start, end in events:
        start.record()
        graph.replay()
        end.record()
    torch.cuda.synchronize()
    us = statistics.median(s.elapsed_time(e) * 1000 / CALLS for s, e in events)
    graph.reset()
    return us


def run_case(ca, tp, rank, m, n, dtype):
    x, ref = make_inputs(tp, rank, n * 1000 + m, m, n, dtype)
    nbytes = x.numel() * x.element_size()
    rccl_buf = x.clone()
    group = get_tp_group().device_group
    cands = {"prod": lambda: tensor_model_parallel_all_reduce(x)}
    if ca.should_lamport_ar(x):
        cands["lamport_1shot"] = lambda: ca.lamport_all_reduce(x)
    if ca.should_lamport_ar(x, two_shot=True):
        cands["lamport_2shot"] = lambda: ca.lamport_all_reduce(x, two_shot=True)
        cands["lamport_split"] = lambda: ca.lamport_all_reduce(
            x, two_shot=True, split=True
        )
    if ca.should_custom_ar(x):

        def car():
            with lamport_off(ca):
                return ca.custom_all_reduce(x)

        cands["car"] = car

    def rccl():
        dist.all_reduce(rccl_buf, group=group)
        return rccl_buf

    ret = {"tp": tp, "m": m, "n": n, "dtype": str(dtype)[6:], "KB": nbytes / 1024}
    ret["expect"] = expect_route(
        x, tp, ca._lamport_ar_max_bytes, ca._car_max_size, ca._plain_ar_max_size
    )
    ret["route"] = launched(cands["prod"])
    ret["route ok"] = ret["route"] == ret["expect"]
    if "car" in cands:
        ret["car route"] = launched(cands["car"])
        ret["route ok"] &= ret["car route"] == car_route(nbytes, tp)
    for name, fn in cands.items():
        ret[f"{name} bitdiff"] = bit_mismatch(fn(), ref)
    rccl_buf.copy_(x)
    ret["rccl bitdiff"] = bit_mismatch(rccl(), ref)
    cands["rccl"] = rccl
    for name, fn in cands.items():
        us = time_graph(fn)
        ret[f"{name} us"] = us
        ret[f"{name} TB/s"] = nbytes / us / 1e6
    return ret


def check_mixed_sequence(ca, tp, rank):
    """Both Lamport all-reduces between the other Lamport ops on the one inbox,
    eager and in a graph, against the reference bit for bit."""
    worst, calls = 0, 0
    g = torch.Generator(device="cuda").manual_seed(4321)
    bf16 = torch.bfloat16

    def ar(seed, m, n, two_shot, nan=False, split=False, dtype=bf16):
        nonlocal worst, calls
        x, ref = make_inputs(tp, rank, seed, m, n, dtype, nan=nan)
        assert ca.should_lamport_ar(x, two_shot), (m, n, two_shot, dtype)
        out = ca.lamport_all_reduce(x, two_shot, split and two_shot)
        worst = max(worst, bit_mismatch(out, ref))
        calls += 1

    def add(m, n):
        if not ca._lamport_max_bytes:
            return
        x = torch.randn((m, n), device="cuda", generator=g).to(bf16)
        assert ca.should_lamport_ar_add(x, x), (m, n)
        tensor_model_parallel_all_reduce_add(x, x)

    def rms(m, n):
        if not ca._lamport_max_bytes:
            return
        x = torch.randn((m, n), device="cuda", generator=g).to(bf16)
        res = torch.randn((m, n), device="cuda", generator=g).to(bf16)
        w = torch.randn((n,), device="cuda", generator=g).to(bf16)
        assert ca.should_lamport_ar_rms(x, res, w, n), (m, n)
        tensor_model_parallel_fused_allreduce_rmsnorm(x, res, w, 1e-6)

    def ag(seed, shape, dtype, dim):
        nonlocal worst, calls
        if not ca._lamport_max_bytes:
            return
        x, _, want = ag_inputs(tp, rank, seed, shape, dtype, dim)
        assert ca.should_lamport_ag(x, dim), (shape, dim)
        out = tensor_model_parallel_all_gather(x, use_custom=True, dim=dim)
        worst = max(worst, bit_mismatch(out, want))
        calls += 1

    for i, (m, n) in enumerate(MIXED_AR * 4):
        # one-shot, fused and split two-shots, every fourth two-shot fp32
        ar(
            i,
            m,
            n,
            two_shot=i % 2 == 1,
            nan=i % 5 == 0,
            split=i % 3 == 1,
            dtype=torch.float32 if i % 4 == 3 else bf16,
        )
        if i % 3 == 0:
            add(*MIXED_ADD[i % len(MIXED_ADD)])
        if i % 4 == 1:
            rms(*MIXED_RMS[i % len(MIXED_RMS)])
        if i % 5 == 2:
            ag(i, *MIXED_AG[i % len(MIXED_AG)])
    # the two-shot back to back, the same and then other sizes, fused and split
    for i in range(6):
        ar(200 + i, *MIXED_AR[i // 2], two_shot=True, split=i % 2 == 1)
    # the two-shot above the one-shot cap, up to tp x the cap: just over it
    # (the last chunks short or empty), the full size, sizes in between; each
    # followed by a one-shot at the cap, which takes every wave of the inbox
    cap = ca._lamport_ar_max_bytes // 2  # bf16 values
    mid = (tp + 1) * cap // 2 // 8 * 8 + 8 * 5
    big = [(1, cap + 8), (1, tp * cap), (1, tp * cap - 8 * 33), (1, mid)]
    for i, (m, n) in enumerate(big):
        ar(300 + i, m, n, two_shot=True, nan=i == 0, split=i % 2 == 0)
        ar(310 + i, 1, cap, two_shot=False)
        rms(*MIXED_RMS[i % len(MIXED_RMS)])
        ar(320 + i, m, n, two_shot=True, split=i % 2 == 1)
        ag(330 + i, *MIXED_AG[i % len(MIXED_AG)])
        add(*MIXED_ADD[i % len(MIXED_ADD)])

    graph_ar = GRAPH_AR + [(1, tp * cap, True), (1, cap, False), (1, cap + 8, True)]
    ins = [make_inputs(tp, rank, 0, m, n, bf16)[0] for m, n, _ in graph_ar]
    graph = torch.cuda.CUDAGraph()
    with graph_capture() as gc, torch.cuda.graph(graph, stream=gc.stream):
        outs = [
            ca.lamport_all_reduce(x, two_shot)
            for x, (_, _, two_shot) in zip(ins, graph_ar)
        ]
    for rep in range(6):
        refs = []
        for j, ((m, n, _), x) in enumerate(zip(graph_ar, ins)):
            nx, ref = make_inputs(tp, rank, 500 + 10 * rep + j, m, n, bf16)
            x.copy_(nx)
            refs.append(ref)
        graph.replay()
        torch.cuda.synchronize()
        for o, ref in zip(outs, refs):
            worst = max(worst, bit_mismatch(o, ref))
            calls += 1
        ar(900 + rep, *MIXED_AR[rep % len(MIXED_AR)], two_shot=rep % 2 == 0)
        add(*MIXED_ADD[rep % len(MIXED_ADD)])
        rms(*MIXED_RMS[rep % len(MIXED_RMS)])
    graph.reset()
    return {"tp": tp, "calls": calls, "max bitdiff": worst}


def check_strided_values(ca, tp, rank, dtype):
    """Public-bound multi-tile/tail samples with fresh values on one inbox.

    Check the captured grid and symbol for each sample. Report paths where
    the admitted input actually fits in one pass, including small splits.
    """
    own = {
        "properties": public_properties(rank),
        "cap": ca._lamport_ar_max_bytes,
    }
    peers = [None] * tp
    dist.all_gather_object(peers, own, group=get_tp_group().cpu_group)
    cap = min(p["cap"] for p in peers)
    assert cap > 0, "plain Lamport inbox disabled"
    plan = sample_plan(
        [p["properties"] for p in peers], cap, tp, bf16=dtype == torch.bfloat16
    )
    if dtype == torch.float32:
        plan = [p for p in plan if p["kind"] not in ("one-shot", "add")]
    if not ca._lamport_max_bytes:
        plan = [p for p in plan if p["kind"] != "add"]
    calls = 0
    guaranteed = {p["kind"]: p["bytes"] for p in plan if p["guaranteed"]}
    # Adjacent whole-pack tails preserve a short logical tile/chunk.
    samples = [
        (p["kind"], size)
        for p in plan
        for size in (p["bytes"], p["bytes"] - 16)
        if size > 0
    ]

    def inputs(kind, size, seed, exceptional=False):
        return cpu_inputs(
            tp,
            rank,
            seed,
            size // dtype.itemsize,
            dtype,
            add=kind == "add",
            exceptional=exceptional,
        )

    def invoke(kind, x, other):
        if kind == "add":
            assert ca.should_lamport_ar_add(x, other)
            return ca.lamport_ar_add(x, other)
        split = kind.startswith("split")
        two_shot = kind == "two-shot" or split
        assert ca.should_lamport_ar(x, two_shot)
        return ca.lamport_all_reduce(x, two_shot, split)

    for rep in range(6):
        for index, (kind, size) in enumerate(samples):
            x, other, ref = inputs(
                kind, size, 100 + rep * len(samples) + index, exceptional=rep % 3 == 2
            )
            x = x.to(f"cuda:{rank}")
            other = None if other is None else other.to(f"cuda:{rank}")
            out = invoke(kind, x, other)
            torch.cuda.synchronize()
            assert bit_mismatch(out.cpu(), ref) == 0, (kind, size, "eager")
            calls += 1
    tensors = []
    for index, (kind, size) in enumerate(samples):
        x, other, _ = inputs(kind, size, 800 + index)
        tensors.append(
            (x.to(f"cuda:{rank}"), None if other is None else other.to(f"cuda:{rank}"))
        )
    with ca.capture():
        for (kind, _), (x, other) in zip(samples, tensors):
            invoke(kind, x, other)
        hip = load_hip_runtime()
        graph = torch.cuda.CUDAGraph()
        outs, launches = [], []
        with torch.cuda.graph(graph):
            stream = torch.cuda.current_stream().cuda_stream
            for (kind, _), (x, other) in zip(samples, tensors):
                outs.append(invoke(kind, x, other))
                launches.append(captured_kernel(hip, stream))

    # Check after capture and before replay, with no outstanding collectives.
    multi_tile = set()
    for (kind, size), params in zip(samples, launches):
        if check_launch(
            hip,
            params,
            kind,
            size,
            tp,
            own["properties"]["cus"],
            dtype == torch.bfloat16,
            guaranteed.get(kind) == size,
        ):
            multi_tile.add(kind)
    gaps = [p["kind"] for p in plan if p["kind"] not in multi_tile]
    for rep in range(6):
        refs = []
        for index, ((kind, size), (x, other)) in enumerate(zip(samples, tensors)):
            nx, no, ref = inputs(
                kind, size, 900 + rep * len(samples) + index, exceptional=rep % 3 == 2
            )
            x.copy_(nx)
            if other is not None:
                other.copy_(no)
            refs.append(ref)
        graph.replay()
        torch.cuda.synchronize()
        for (kind, size), out, ref in zip(samples, outs, refs):
            assert bit_mismatch(out.cpu(), ref) == 0, (kind, size, "graph")
            calls += 1
    graph.reset()
    return {
        "value calls": calls,
        "single-pass only": f"{dtype}: {','.join(gaps) or 'none'}",
    }


def check_capacity_mismatch(ca, tp, rank):
    """Replay the init handshake with one altered report on the real CPU group."""
    capacities = aiter.lamport_grid_capacities_gfx1250(ca._ptr)
    if rank == 0:
        capacities[-1] += 1
    # Reuse the allocated inbox. The native constructor only runs once.
    with (
        patch.object(ca, "_alloc_lamport_inbox", return_value=[]),
        patch.object(aiter, "init_lamport_ar_rms_gfx1250"),
        patch.object(aiter, "lamport_grid_capacities_gfx1250", return_value=capacities),
    ):
        try:
            ca._init_lamport_ar_rms(tp)
        except RuntimeError as exc:
            if "matching per-rank launch capacities" not in str(exc):
                raise
        else:
            raise AssertionError("accepted inconsistent Lamport launch capacities")


def worker(tp, rank, cases, init_method):
    torch.cuda.set_device(rank)
    set_custom_all_reduce(True)
    init_distributed_environment(
        world_size=tp, rank=rank, distributed_init_method=init_method
    )
    ensure_model_parallel_initialized(tp, 1)
    ca = get_tp_group().device_communicator.ca_comm
    assert ca is not None and not ca.disabled, "custom allreduce is disabled"
    if tp in (2, 4):
        assert ca._lamport_max_bytes > 0, "the Lamport AR + RMSNorm inbox is off"
    assert ca._lamport_ar_max_bytes > 0, "the Lamport all-reduce is off"
    dist.all_reduce(torch.zeros(1, device="cuda"), group=get_tp_group().device_group)

    check_capacity_mismatch(ca, tp, rank)
    mixed = check_mixed_sequence(ca, tp, rank)
    assert mixed["max bitdiff"] == 0, mixed
    value_checks = [
        check_strided_values(ca, tp, rank, dtype)
        for dtype in dict.fromkeys(case[2] for case in cases)
    ]
    mixed.update(
        {
            "value calls": sum(x["value calls"] for x in value_checks),
            "single-pass only": ";".join(x["single-pass only"] for x in value_checks),
        }
    )
    rows = [run_case(ca, tp, rank, *c) for c in cases]

    torch.cuda.synchronize()
    get_tp_group().barrier()
    destroy_model_parallel()
    destroy_distributed_environment()
    return rows, mixed


def merge_ranks(per_rank):
    """Slowest rank's time and the worst mismatch of any rank, case by case."""
    merged = []
    for cells in zip(*per_rank):
        row = dict(cells[0])
        for k in row:
            if k.endswith((" us", "bitdiff")):
                row[k] = max(c[k] for c in cells)
            elif k == "route ok":
                row[k] = all(c[k] for c in cells)
            elif k.endswith(" TB/s"):
                row[k] = min(c[k] for c in cells)
        merged.append(row)
    return merged


def run_tp(tp, cases):
    init_method = get_distributed_init_method(get_ip(), get_open_port())
    with Pool(processes=tp) as pool:
        jobs = [
            pool.apply_async(worker, (tp, r, cases, init_method)) for r in range(tp)
        ]
        # a protocol bug hangs instead of failing
        results = [j.get(timeout=3600) for j in jobs]
    rows = merge_ranks([r[0] for r in results])
    mixed = merge_ranks([[r[1]] for r in results])[0]
    return rows, mixed


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description=__doc__,
    )
    # -t/--tp, -d/--dtype and --full; read with resolve_multigpu_args.
    add_multigpu_args(parser, tp_choices=(2, 4, 8), dtypes=("bf16", "fp16", "fp32"))
    parser.add_argument(
        "-m",
        type=int,
        nargs="*",
        default=[1, 4, 16, 32, 64, 128, 256, 384, 512, 768, 1024],
    )
    parser.add_argument("-n", type=int, nargs="*", default=[7168])
    parser.add_argument(
        "--size",
        type=parse_size,
        nargs="*",
        default=[],
        help="bytes a rank, e.g. 1k 2m (KiB / MiB); a [1, size] tensor each,\n"
        "instead of -m x -n",
    )
    args = parser.parse_args()
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "gfx1250 Lamport all-reduce unsupported on %s; skipping", get_gfx_runtime()
        )
        return
    ngpus = torch.cuda.device_count()
    tps, dts = resolve_multigpu_args(args)

    if args.size:
        cases = [
            (1, size // dtype.itemsize, dtype)
            for dtype, size in itertools.product(dts, args.size)
        ]
    else:
        cases = list(itertools.product(args.m, args.n, dts))
    set_start_method("spawn", force=True)
    rows, mixed = [], []
    for tp in tps:
        if tp > ngpus:
            aiter.logger.warning("tp%d needs %d GPUs, have %d", tp, tp, ngpus)
            continue
        tp_rows, tp_mixed = run_tp(tp, cases)
        rows += tp_rows
        mixed.append(tp_mixed)
    if not rows:
        return
    df = pd.DataFrame(rows)
    aiter.logger.info(
        "Lamport all-reduce summary (markdown):\n%s",
        df.to_markdown(index=False, floatfmt=".3g"),
    )
    bad = df[~df["route ok"]]
    if len(bad):
        aiter.logger.warning(
            "%d cases ran another kernel than the routing rules give:\n%s",
            len(bad),
            bad[["tp", "m", "n", "dtype", "expect", "route"]],
        )
    aiter.logger.info(
        "Lamport all-reduce mixed sequence (markdown):\n%s",
        pd.DataFrame(mixed).to_markdown(index=False),
    )


if __name__ == "__main__":
    main()
