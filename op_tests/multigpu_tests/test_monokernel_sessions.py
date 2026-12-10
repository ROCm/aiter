# SPDX-License-Identifier: MIT
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Both monokernel sessions in one process, called in the order a transformer block calls them.

MORI keeps one SDMA queue per pair of GPUs for the whole process, so the pre- and post-attention
monokernels' copies to a peer go on the same queue, which the pre-attention monokernel drains inside
its kernel. Each session's own test runs it alone; this one runs both, --iters times: the
pre-attention monokernel (A6W6 host, Wan's prep), a stand-in for the attention (--attention-us of
BF16 GEMMs), the post-attention monokernel with a gated residual, and a stand-in for the rest of the
block (--gap-us). The inputs cycle through --inputs sets that differ per rank and set.

Every call's results must match, bit for bit, the same session's results for the same inputs from a
reference call made alone, with nothing else in flight on any rank; the comparisons run on the
stream, so the loop never waits on the host. The post-attention references must also match the A6W6
host ops on RCCL's all-to-all; the pre-attention monokernel's own test checks its results. Per
session, the loop's call times are reported as the median, the 99th percentile and the maximum over
all ranks, with the number of calls slower than five times the median, and so are the stand-ins':
a stand-in waits on no peer, so when it is slow too, the node paused the GPU (as kernel memory
compaction does on some nodes), not the sessions.

A world reruns, up to three times, when no rank reports an error and every rank that died by a
signal was bootstrapping MORI, as in MORI's bootstrap port race. A death after that fails the run.
"""

from __future__ import annotations

import argparse
import itertools
import queue
import socket
import time
import traceback
from multiprocessing import freeze_support, get_context
from types import SimpleNamespace

import pandas as pd
import torch
import torch.distributed as dist

import aiter
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import benchmark

HEAD_DIM = 128
EPS = 1e-6
# Global tokens past the valid sequence for profiles with direct K/V output, as Wan2.2
# 720p (75600 valid of 75776 on 8 ranks).
KV_TRIM = 176
ATTEMPTS = 3
SLOW = 5

_CTX = SimpleNamespace()


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _bits(t):
    """``t``'s elements as integers of the same width, for an exact comparison."""
    return t.view({1: torch.uint8, 2: torch.int16, 4: torch.int32}[t.element_size()])


def _mismatches(got, want):
    return (_bits(got) != _bits(want)).sum()


def _exact(got, want, label):
    wrong = int(_mismatches(got, want))
    if wrong:
        raise AssertionError(f"{label}: {wrong} of {got.numel()} differ")


def _pre_session(rows, heads, K, profile_name, sets):
    """The pre-attention monokernel as Wan's self-attention input runs it, and its call on
    input set ``s``: the received payloads and scales of Q, K and V."""
    from aiter.ops.flydsl.attention_a2a_profiles import attention_a2a_profile
    from aiter.ops.flydsl.pre_attention_monokernel import (
        PreAttentionMonokernel,
        PrepSpec,
        host_weight_order,
    )

    rank, world, device = _CTX.rank, _CTX.world_size, _CTX.device
    profile = attention_a2a_profile(profile_name)
    prep = PrepSpec("rms_across_heads", "interleaved", True, profile.hadamard, EPS)
    R = heads * HEAD_DIM
    gen = torch.Generator(device=device).manual_seed(0)
    raw, biases, params = [], [], []
    for _ in range(3):
        w = torch.randn(R, K, device=device, generator=gen, dtype=torch.bfloat16)
        raw.append(w * 0.02)
        biases.append(torch.randn(R, device=device, generator=gen).bfloat16().float())
        norm = 1 + 0.1 * torch.randn(R, device=device, generator=gen)
        params.append({"weight": norm.bfloat16().float()})
    order = host_weight_order(3 * R).to(device)
    weight, weight_scale = aiter.quant_mxfp6_gemm(torch.cat(raw)[order].contiguous())
    columns = prep.pack_columns(None, torch.cat(biases), params[:2], heads, n=3 * R)
    gen = torch.Generator(device=device).manual_seed(100 + rank)
    angles = torch.rand(rows, HEAD_DIM // 2, device=device, generator=gen) * 6.28
    tables = prep.pack_tables({"cos": angles.cos(), "sin": angles.sin()})
    inputs = [
        aiter.quant_mxfp6_gemm(
            torch.randn(rows, K, device=device, generator=gen, dtype=torch.bfloat16)
        )
        for _ in range(sets)
    ]
    valid_kv_len = rows * world - KV_TRIM if profile.direct_kv_output else None
    mono = PreAttentionMonokernel(
        rank=rank,
        world_size=world,
        rows=rows,
        K=K,
        heads=heads,
        profile=profile,
        group=_CTX.cpu_group,
        prep=prep,
        valid_kv_len=valid_kv_len,
        gemm="a6w6",
    )

    def call(s):
        x, x_scale = inputs[s]
        results = mono(x, x_scale, weight, columns, tables, weight_scale=weight_scale)
        return [t for result in results for t in (result.payload, result.scale)]

    return mono, call


def _post_session(rows, heads_local, n, sets):
    """The post-attention monokernel with a gated residual, as Wan's self-attention output
    runs it, its call on input set ``s``, and the A6W6 host ops' result for that set on
    RCCL's all-to-all."""
    from aiter.ops.flydsl.a6w6_host_ops import a6w6_host_linear
    from aiter.ops.flydsl.kernels.gemm_a6w6_4wave_host import host_weight_order
    from aiter.ops.flydsl.post_attention_monokernel import PostAttentionMonokernel

    rank, world, device = _CTX.rank, _CTX.world_size, _CTX.device
    k = world * heads_local * HEAD_DIM
    gen = torch.Generator(device=device).manual_seed(rows + n)
    weight = (torch.randn(n, k, device=device, generator=gen) * k**-0.5).to(
        torch.bfloat16
    )
    packed, scale = aiter.quant_mxfp6_gemm(weight[host_weight_order(n).to(device)])
    bias = torch.randn(n, device=device, generator=gen) * 0.1
    gen.manual_seed(1000 + rank)
    residual = (torch.randn(rows, n, device=device, generator=gen) * 3).to(
        torch.bfloat16
    )
    gate = torch.randn(n, device=device, generator=gen) * 0.5
    attentions = [
        (
            torch.randn(
                world * rows, heads_local * HEAD_DIM, device=device, generator=gen
            )
            * 0.5
        ).to(torch.bfloat16)
        for _ in range(sets)
    ]
    mono = PostAttentionMonokernel(
        rank=rank,
        world_size=world,
        rows=rows,
        heads_local=heads_local,
        out_features=n,
        group=dist.group.WORLD,
    )

    def call(s):
        return mono(attentions[s], packed, scale, bias, residual=residual, gate=gate)

    def expected(s):
        x = attentions[s].view(world, rows, -1).contiguous()
        y = torch.empty_like(x)
        dist.all_to_all_single(y, x)
        a, a_scale = aiter.quant_mxfp6_gemm(
            y.permute(1, 0, 2).reshape(rows, -1).contiguous()
        )
        return a6w6_host_linear(
            a,
            a_scale,
            packed,
            scale,
            bias,
            rows=rows,
            in_features=k,
            residual=residual,
            gate=gate,
        )

    return mono, call, expected


def _busy():
    """A BF16 GEMM standing in for a block's other work, and its time in us."""
    a = torch.randn(4096, 4096, device=_CTX.device, dtype=torch.bfloat16)
    out = torch.empty_like(a)

    def run():
        torch.mm(a, a, out=out)

    for _ in range(5):
        run()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(50):
        run()
    end.record()
    end.synchronize()
    return run, start.elapsed_time(end) * 1000 / 50


def _alone(call, s):
    """``call(s)`` with nothing else in flight on any rank, its results copied."""
    torch.cuda.synchronize()
    dist.barrier(group=_CTX.cpu_group)
    got = call(s)
    torch.cuda.synchronize()
    return [t.clone() for t in got] if isinstance(got, list) else got.clone()


def _stats(us):
    """Median, 99th percentile, maximum and the count over SLOW times the median."""
    ordered = sorted(us)
    median = ordered[len(ordered) // 2]
    p99 = ordered[min(len(ordered) - 1, (99 * len(ordered)) // 100)]
    return median, p99, ordered[-1], sum(t > SLOW * median for t in us)


def _gather(value):
    values = [None] * _CTX.world_size
    dist.all_gather_object(values, value, group=_CTX.cpu_group)
    return values


def _run_case(sessions, rows, heads, K, n, profile, iters, sets, attention_us, gap_us):
    rank, world, device = _CTX.rank, _CTX.world_size, _CTX.device
    _CTX.bootstrapping[rank] = 1
    pre, pre_call = _pre_session(rows, heads, K, profile, sets)
    sessions.append(pre)
    post, post_call, post_expected = _post_session(rows, heads // world, n, sets)
    sessions.append(post)
    _CTX.bootstrapping[rank] = 0
    # The same stand-ins on every rank, so that they add no skew of their own.
    busy, busy_us = _busy()
    busy_us = sorted(_gather(busy_us))[world // 2]
    attention_reps, gap_reps = round(attention_us / busy_us), round(gap_us / busy_us)

    pre_refs = [_alone(pre_call, s) for s in range(sets)]
    post_refs = [_alone(post_call, s) for s in range(sets)]
    # Every rank runs every collective before any of them compares.
    wants = [post_expected(s) for s in range(sets)]
    failure = None
    try:
        for s in range(sets):
            _exact(post_refs[s], wants[s], f"rank {rank} set {s}: post-attention alone")
    except AssertionError as exc:
        failure = exc
        traceback.print_exc()
    _agree(world, failure, "the post-attention monokernel alone against the host ops")

    events = [
        [torch.cuda.Event(enable_timing=True) for _ in range(4)] for _ in range(iters)
    ]
    bad = torch.zeros(2, dtype=torch.int64, device=device)
    torch.cuda.synchronize()
    dist.barrier(group=_CTX.cpu_group)
    start = time.perf_counter()
    for i in range(iters):
        s, e = i % sets, events[i]
        e[0].record()
        got = pre_call(s)
        e[1].record()
        for _ in range(attention_reps):
            busy()
        e[2].record()
        out = post_call(s)
        e[3].record()
        # On the stream, before a peer refills the pre-attention receive buffers.
        bad[0] += sum(_mismatches(g, w) for g, w in zip(got, pre_refs[s]))
        bad[1] += _mismatches(out, post_refs[s])
        for _ in range(gap_reps):
            busy()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    timings = _gather(
        {
            "wrong": tuple(bad.tolist()),
            "pre": _stats([e[0].elapsed_time(e[1]) * 1000 for e in events]),
            "post": _stats([e[2].elapsed_time(e[3]) * 1000 for e in events]),
            "attention": _stats([e[1].elapsed_time(e[2]) * 1000 for e in events]),
            "gap": _stats(
                [a[3].elapsed_time(b[0]) * 1000 for a, b in itertools.pairwise(events)]
            ),
            "block_us": seconds * 1e6 / iters,
        }
    )
    wrong = [t["wrong"] for t in timings]
    if any(any(w) for w in wrong):
        raise AssertionError(
            f"elements that differ from the calls alone over {iters} blocks, per rank "
            f"(pre-attention, post-attention): {wrong}"
        )
    row = {"gfx": get_gfx_runtime()}
    for name in ("pre", "post", "attention", "gap"):
        median, p99, worst, slow = zip(*(t[name] for t in timings))
        row[f"{name} p50 us"] = max(median)
        row[f"{name} p99 us"] = max(p99)
        row[f"{name} max us"] = max(worst)
        row[f"{name} slow"] = sum(slow)
    row["block us"] = max(t["block_us"] for t in timings)
    row["stand-ins us"] = busy_us * (attention_reps + gap_reps)
    return row


def _agree(world_size, failure, label):
    """Every rank raises if any failed: a call waits on every peer, so no rank may go on
    alone."""
    flags = torch.zeros(world_size, dtype=torch.int32)
    flags[_CTX.rank] = failure is not None
    dist.all_reduce(flags, group=_CTX.cpu_group)
    failed = flags.nonzero().flatten().tolist()
    if failed:
        raise RuntimeError(f"{label}: failed on rank(s) {failed}")


@benchmark()
def test_sessions(
    world_size, rows, heads, K, n, profile, iters, sets, attention_us, gap_us
):
    label = (
        f"rows={rows} heads={heads} K={K} out={n} {profile} iters={iters} "
        f"inputs={sets} attention_us={attention_us} gap_us={gap_us}"
    )
    sessions = []
    row = None
    failure = None
    try:
        row = _run_case(
            sessions, rows, heads, K, n, profile, iters, sets, attention_us, gap_us
        )
    except Exception as exc:  # noqa: BLE001
        failure = exc
        traceback.print_exc()
    _agree(world_size, failure, label)
    for session in reversed(sessions):
        session.close()
    return row


def _run_rank(rank, world_size, port, cases, results, bootstrapping):
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "cpu:gloo,cuda:nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        device_id=device,
    )
    _CTX.rank, _CTX.world_size, _CTX.device = rank, world_size, device
    _CTX.bootstrapping = bootstrapping
    try:
        _CTX.cpu_group = dist.new_group(backend="gloo")
        rows = []
        with torch.inference_mode():
            for case in cases:
                rows.append(test_sessions(world_size, *case))
        results.put((rank, rows, None))
    except Exception:
        results.put((rank, None, traceback.format_exc()))
        raise
    finally:
        dist.destroy_process_group()


def _wait(procs, results, reports, grace=120):
    """Exit codes when the first rank failed (or all finished); the rest are killed after
    ``grace`` seconds, since they wait on the failed rank."""
    first = None
    failed_at = None
    while True:
        try:
            rank, rows, error = results.get(timeout=1)
            reports[rank] = (rows, error)
            continue
        except queue.Empty:
            pass
        codes = [proc.exitcode for proc in procs]
        if all(code is not None for code in codes):
            return first or codes
        if failed_at is None and any(code not in (None, 0) for code in codes):
            first, failed_at = codes, time.monotonic()
        if failed_at is not None and time.monotonic() - failed_at > grace:
            for proc in procs:
                if proc.exitcode is None:
                    proc.kill()
            for proc in procs:
                proc.join()
            return first


def _run_world(world_size, cases):
    if torch.cuda.device_count() < world_size:
        aiter.logger.warning(
            "requires %d GPUs, found %d; skipping",
            world_size,
            torch.cuda.device_count(),
        )
        return []
    context = get_context("spawn")
    for attempt in range(1, ATTEMPTS + 1):
        results = context.Queue()
        # Per rank, set while it bootstraps MORI (the sessions' communicators). Shared
        # memory rather than the queue, as a rank's last messages are lost when it dies.
        bootstrapping = context.Array("b", [0] * world_size, lock=False)
        port = _free_port()
        procs = [
            context.Process(
                target=_run_rank,
                args=(rank, world_size, port, cases, results, bootstrapping),
            )
            for rank in range(world_size)
        ]
        for proc in procs:
            proc.start()
        reports = {}
        codes = _wait(procs, results, reports)
        if all(code == 0 for code in codes):
            return reports[0][0]
        errors = [error for _, error in reports.values() if error]
        died = [
            rank for rank, code in enumerate(codes) if code is not None and code < 0
        ]
        if errors or not died or not all(bootstrapping[rank] for rank in died):
            raise RuntimeError(
                f"world {world_size} failed, exit codes {codes}:\n" + "\n".join(errors)
            )
        aiter.logger.warning(
            "world %d attempt %d: rank(s) %s died by a signal while bootstrapping MORI "
            "(exit codes %s), likely its bootstrap port race; rerunning",
            world_size,
            attempt,
            died,
            codes,
        )
    raise RuntimeError(f"world {world_size}: ranks died in all {ATTEMPTS} attempts")


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="Both monokernel sessions, interleaved as a transformer block calls them",
    )
    parser.add_argument(
        "-w",
        "--world-sizes",
        type=int,
        nargs="*",
        choices=(2, 4, 8),
        default=[8],
        help="ranks per run",
    )
    parser.add_argument(
        "-s",
        "--shape",
        type=str,
        default="9472,40,5120,5120",
        help="rows per rank, heads, the projections' K and the output projection's width "
        "(default: Wan2.2 A14B 720p on 8 ranks)",
    )
    parser.add_argument(
        "-p", "--profile", default="e4m3-e4m3", help="the Attention A2A profile"
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=3200,
        help="blocks (default: a 40-step Wan2.2 video's self-attention calls)",
    )
    parser.add_argument(
        "--inputs", type=int, default=4, help="input sets the blocks cycle through"
    )
    parser.add_argument(
        "--attention-us",
        type=float,
        default=0.0,
        help="GEMM time standing in for the attention, between the two sessions",
    )
    parser.add_argument(
        "--gap-us",
        type=float,
        default=0.0,
        help="GEMM time standing in for the rest of the block, after the post-attention "
        "monokernel",
    )
    args = parser.parse_args()
    if not torch.cuda.is_available() or get_gfx_runtime() != "gfx950":
        aiter.logger.warning("the monokernel sessions need gfx950; skipping")
        return 0
    rows, heads, K, n = (int(v) for v in args.shape.split(","))
    case = (
        rows,
        heads,
        K,
        n,
        args.profile,
        args.iters,
        args.inputs,
        args.attention_us,
        args.gap_us,
    )
    table = []
    for world_size in args.world_sizes:
        table += _run_world(world_size, [case])
    df = pd.DataFrame(table)
    aiter.logger.info(
        "monokernel sessions summary (markdown):\n%s", df.to_markdown(index=False)
    )
    print(f"completed rows={len(table)} failures=0", flush=True)
    return 0


if __name__ == "__main__":
    freeze_support()
    raise SystemExit(main())
