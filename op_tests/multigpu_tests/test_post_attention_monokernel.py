# SPDX-License-Identifier: MIT
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Multi-rank correctness and timing for the post-attention monokernel.

One row per (world_size, rows, heads_local, out_features). Every row runs --rounds rounds of
four calls back to back, with no synchronization between them (both receive parities, twice
a round): a plain projection, a gated residual, a residual with a gate of ones and a plain
one again, each on a stand-in attention output that differs per rank and call. Afterwards
every call's result must match, bit for bit and on every rank, the A6W6 host ops on the
output all-to-all's result (RCCL's) with the same epilogue; the plain projection must also
be within MXFP6 error of the BF16 one. A flag that landed before its data, or a stale line
of a receive buffer, shows as a mismatch. A call on another stream must then be refused, and
one call is timed. With --wrap the calls take the flags across their 32-bit wrap. Before the
worlds run, MORI_ENABLE_SDMA off must be refused.

A world reruns, up to three times, when no rank reports an error and every rank that died
by a signal was bootstrapping MORI, as in MORI's bootstrap port race. A death after that
fails the run.
"""

from __future__ import annotations

import argparse
import os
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
from aiter.test_common import benchmark, run_perftest

HEAD_DIM = 128
ATTEMPTS = 3
EPILOGUES = ("plain", "gated", "ones", "plain")

_CTX = SimpleNamespace()


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _attention(call, rows, heads_local):
    """This rank's stand-in attention output, [W * rows, heads_local * 128] BF16."""
    s = _CTX.world_size * rows
    row = torch.arange(s, device=_CTX.device, dtype=torch.float32).view(s, 1, 1)
    head = torch.arange(heads_local, device=_CTX.device, dtype=torch.float32)
    dim = torch.arange(HEAD_DIM, device=_CTX.device, dtype=torch.float32)
    x = torch.sin(
        row * 0.0013
        + head.view(1, -1, 1) * 0.37
        + dim.view(1, 1, -1) * 0.011
        + _CTX.rank * 1.3
        + call * 0.71
    )
    return x.reshape(s, heads_local * HEAD_DIM).to(torch.bfloat16)


def _exchanged(attention, rows):
    """This rank's rows of every rank's heads, [rows, W * heads_local * 128], in the output
    all-to-all's order."""
    world = _CTX.world_size
    x = attention.view(world, rows, -1).contiguous()
    y = torch.empty_like(x)
    dist.all_to_all_single(y, x)
    return y.permute(1, 0, 2).reshape(rows, -1)


def _exact(got, want, label):
    wrong = int((got.view(torch.int16) != want.view(torch.int16)).sum())
    if wrong:
        raise AssertionError(f"{label}: {wrong} of {got.numel()} differ")


def _build(rows, heads_local, n, rounds):
    from aiter.ops.flydsl.kernels.gemm_a6w6_4wave_host import host_weight_order
    from aiter.ops.flydsl.post_attention_monokernel import PostAttentionMonokernel

    world, device = _CTX.world_size, _CTX.device
    k = world * heads_local * HEAD_DIM
    g = torch.Generator(device=device).manual_seed(rows + n)
    weight = (torch.randn(n, k, device=device, generator=g) * k**-0.5).to(
        torch.bfloat16
    )
    packed, scale = aiter.quant_mxfp6_gemm(weight[host_weight_order(n).to(device)])
    bias = torch.randn(n, device=device, generator=g) * 0.1
    g.manual_seed(1000 + _CTX.rank)
    residuals = [
        (torch.randn(rows, n, device=device, generator=g) * 3).to(torch.bfloat16)
        for _ in EPILOGUES
    ]
    gates = [torch.randn(n, device=device, generator=g) * 0.5 for _ in EPILOGUES]
    _CTX.bootstrapping[_CTX.rank] = 1
    mono = PostAttentionMonokernel(
        rank=_CTX.rank,
        world_size=world,
        rows=rows,
        heads_local=heads_local,
        out_features=n,
        group=dist.group.WORLD,
    )
    _CTX.bootstrapping[_CTX.rank] = 0
    calls = len(EPILOGUES) * rounds
    attentions = [_attention(i, rows, heads_local) for i in range(calls)]

    def epilogue(i):
        j = i % len(EPILOGUES)
        kind = EPILOGUES[j]
        if kind == "plain":
            return {}
        return {"residual": residuals[j], "gate": gates[j] if kind == "gated" else None}

    def call(i=0):
        return mono(attentions[i], packed, scale, bias, **epilogue(i))

    def check():
        from aiter.ops.flydsl.a6w6_host_ops import a6w6_host_linear

        torch.cuda.synchronize()
        results = [call(i) for i in range(calls)]
        torch.cuda.synchronize()
        for i, got in enumerate(results):
            x = _exchanged(attentions[i], rows)
            a, a_scale = aiter.quant_mxfp6_gemm(x.contiguous())
            want = a6w6_host_linear(
                a, a_scale, packed, scale, bias, rows=rows, in_features=k, **epilogue(i)
            )
            kind = EPILOGUES[i % len(EPILOGUES)]
            label = f"rank {_CTX.rank} call {i + 1} ({kind})"
            _exact(got, want, label)
            if kind == "plain":
                exact = x.float() @ weight.float().t() + bias
                rel = float((got.float() - exact).norm() / exact.norm())
                if rel > 0.05:
                    raise AssertionError(f"{label}: relative error {rel:.4f}")

    return mono, call, check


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
def test_monokernel(world_size, rows, heads_local, out_features, wrap, rounds):
    label = (
        f"rows={rows} heads_local={heads_local} out={out_features} wrap={wrap} "
        f"rounds={rounds}"
    )
    mono = None
    failure = None
    try:
        mono, call, check = _build(rows, heads_local, out_features, rounds)
        if wrap:
            # The checked calls take the flags from 2**31 - 2 on, across 2**31.
            mono._skip_calls(2**31 - 3)
        check()
        _check_stream_refusal(call)
    except Exception as exc:  # noqa: BLE001
        failure = exc
        traceback.print_exc()
    _agree(world_size, failure, label)
    _, us = run_perftest(call, num_iters=20, use_cuda_event=True)
    mono.close()
    k = world_size * heads_local * HEAD_DIM
    flops = 2 * rows * out_features * k
    return {"gfx": get_gfx_runtime(), "us": us, "TFLOPS": flops / us / 1e6, "err": 0.0}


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
                rows.append(test_monokernel(world_size, *case))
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
        # Per rank, set while it bootstraps MORI (a case's session). Shared memory rather
        # than the queue, as a rank's last messages are lost when it dies.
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


def _check_stream_refusal(call):
    """A call on another stream than the session's first is refused before it runs
    anything, so no rank goes on alone."""
    with torch.cuda.stream(torch.cuda.Stream()):
        try:
            call()
        except RuntimeError as exc:
            if "stream" in str(exc):
                return
            raise
    raise AssertionError("a call on another stream was not refused")


def _check_sdma_refusal():
    """MORI_ENABLE_SDMA off leaves the communicator without the SDMA queues the session's
    puts need: the configuration is refused, not run with puts that move no bytes."""
    from aiter.ops.flydsl.post_attention_monokernel import (
        post_attention_monokernel_unsupported,
    )

    saved = os.environ.get("MORI_ENABLE_SDMA")
    try:
        for value in ("0", "off"):
            os.environ["MORI_ENABLE_SDMA"] = value
            reason = post_attention_monokernel_unsupported(
                world_size=2, rows=1024, heads_local=4, out_features=1024
            )
            assert reason is not None and "MORI_ENABLE_SDMA" in reason, (value, reason)
    finally:
        if saved is None:
            os.environ.pop("MORI_ENABLE_SDMA", None)
        else:
            os.environ["MORI_ENABLE_SDMA"] = saved


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="Post-attention monokernel correctness and timing",
    )
    parser.add_argument(
        "-w",
        "--world-sizes",
        type=int,
        nargs="*",
        choices=(2, 4, 8),
        default=[2],
        help="ranks per run",
    )
    parser.add_argument(
        "-s",
        "--shapes",
        type=str,
        nargs="*",
        default=["1024,4,1024"],
        help="rows per rank, heads per rank and out_features (Wan2.2 A14B 720p on 8 "
        "ranks: -w 8 -s 9472,5,5120)",
    )
    parser.add_argument(
        "--wrap",
        action="store_true",
        help="start each case where its checked calls take the flags across 2**31",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=1,
        help="rounds of four checked calls back to back (every result is kept: use "
        "several only at small shapes)",
    )
    args = parser.parse_args()
    if not torch.cuda.is_available() or get_gfx_runtime() != "gfx950":
        aiter.logger.warning("the post-attention monokernel needs gfx950; skipping")
        return 0
    _check_sdma_refusal()
    shapes = [tuple(int(v) for v in shape.split(",")) for shape in args.shapes]
    rows = []
    for world_size in args.world_sizes:
        cases = [
            (m, heads_local, n, args.wrap, args.rounds) for m, heads_local, n in shapes
        ]
        rows += _run_world(world_size, cases)
    df = pd.DataFrame(rows)
    aiter.logger.info(
        "post-attention monokernel summary (markdown):\n%s", df.to_markdown(index=False)
    )
    print(f"completed rows={len(rows)} failures=0", flush=True)
    return 0


if __name__ == "__main__":
    freeze_support()
    raise SystemExit(main())
