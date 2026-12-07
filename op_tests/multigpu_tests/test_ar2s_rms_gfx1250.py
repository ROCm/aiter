# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""TP4 test of the gfx1250 pushed two-shot all-reduce + residual add + RMSNorm
(ar2s), the route of ``tensor_model_parallel_fused_allreduce_rmsnorm`` for bf16
inputs above 32 MiB and up to 288 MiB.

Through the public op, on 4 GPUs, for each hidden size and Gemma on / off:
- the route: ar2s takes a call exactly inside its window and for the hidden
  sizes it is gated to (4096-7168), and not just below or above the window nor
  for 2048 or 8192;
- the values against an fp32 rank-order reference (every rank's input summed in
  fp32 in rank order and rounded to bf16 once, plus the residual): residual_out
  bit for bit, out within one bf16 ulp (the kernel's sum of squares runs in
  another order than torch's) but for at most 1e-6 of the values;
- every rank's outputs are the same;
- sizes change from call to call on one workspace (the grid and the per-block
  epochs change with them), and inputs past one launch are split;
- a CUDA graph captured in ``graph_capture()`` and replayed on new inputs writes
  the eager bytes.
Then again with ``AITER_CUSTOM_AR_AR2S_RMS_MAX_SIZE`` at 48 MiB (more, smaller
launches), and once at 0 (the route off).

usage (4 x gfx1250): python3 op_tests/multigpu_tests/test_ar2s_rms_gfx1250.py
"""

import argparse
import os
import queue
import sys
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

TP = 4
# Each cap's run, all its checks included, finishes well inside this on an
# idle MI455X node; past it (or once a rank has died) the run is stopped.
RUN_TIMEOUT_S = 900
EPS = 1e-6
MIB = 1 << 20
WINDOW = (32 * MIB, 288 * MIB)  # ar2s takes (lo, hi]
HIDDEN = (4096, 7168)  # and these hidden sizes (multiples of 256)


def _ulps(a, b):
    ia = a.contiguous().view(torch.int16).to(torch.int32)
    ib = b.contiguous().view(torch.int16).to(torch.int32)
    ia = torch.where(ia < 0, -32768 - ia, ia)
    ib = torch.where(ib < 0, -32768 - ib, ib)
    return (ia - ib).abs()


def _reference(x, res, w, gemma, group):
    xs = [torch.empty_like(x) for _ in range(TP)]
    dist.all_gather(xs, x, group=group)
    s = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for xi in xs:  # rank order
        s += xi.float()
    res_out = (s.to(torch.bfloat16).float() + res.float()).to(torch.bfloat16)
    r = res_out.float()
    rstd = torch.rsqrt(r.pow(2).mean(-1, keepdim=True) + EPS)
    wf = w.float() + 1.0 if gemma else w.float()
    return (r * (rstd * wf)).to(torch.bfloat16), res_out


def _tokens(hidden):
    """Token counts around and inside the window for this hidden, in an order
    that changes the size (and the grid) from call to call."""
    row = hidden * 2
    lo, hi = WINDOW[0] // row, WINDOW[1] // row
    return [lo + 1, hi, lo, (lo + hi) // 2 + 3, hi + 1, lo + 1]


def worker(rank, port, args, cap, q):
    if cap is not None:
        os.environ["AITER_CUSTOM_AR_AR2S_RMS_MAX_SIZE"] = str(cap)
    torch.cuda.set_device(rank)
    from aiter.dist.communication_op import (
        tensor_model_parallel_fused_allreduce_rmsnorm,
    )
    from aiter.dist.parallel_state import (
        ensure_model_parallel_initialized,
        get_tp_group,
        graph_capture,
        init_distributed_environment,
        set_custom_all_reduce,
    )

    set_custom_all_reduce(True)
    init_distributed_environment(
        world_size=TP, rank=rank, distributed_init_method=f"tcp://127.0.0.1:{port}"
    )
    ensure_model_parallel_initialized(TP, 1)
    tp = get_tp_group()
    group = tp.device_group
    ca = tp.device_communicator.ca_comm
    on = bool(ca is not None and getattr(ca, "_ar2s_ctx", 0))
    calls = []
    if on:
        ar2s = ca.ar2s_fused_ar_rms

        def counted(*a, **k):
            calls.append(tuple(a[0].shape))
            return ar2s(*a, **k)

        ca.ar2s_fused_ar_rms = counted
    failures = []

    def check(name, ok):
        flag = torch.tensor([int(bool(ok))], device="cuda")
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
        if not flag.item():
            failures.append(name)

    if cap == 0:
        check("cap 0: no inbox", not on)
    else:
        check(f"cap={cap}: inbox set up", on)
    checked = 0
    for hidden in args.hidden:
        routed = on and HIDDEN[0] <= hidden <= HIDDEN[1]
        w = torch.randn(hidden, generator=torch.Generator().manual_seed(hidden)) * 0.1
        w = w.to(torch.bfloat16).cuda()
        for gemma in (True, False):
            for n in _tokens(hidden):
                tag = f"h{hidden} n{n} gemma={gemma} cap={cap}"
                g = torch.Generator(device="cuda").manual_seed(n * 8 + rank)
                x = (torch.randn(n, hidden, device="cuda", generator=g) * 2).bfloat16()
                gr = torch.Generator(device="cuda").manual_seed(n)
                res = torch.randn(n, hidden, device="cuda", generator=gr).bfloat16()
                del calls[:]
                out, res_out = tensor_model_parallel_fused_allreduce_rmsnorm(
                    x, res, w, EPS, gemma_norm=gemma
                )
                nbytes = n * hidden * 2
                want_ar2s = routed and WINDOW[0] < nbytes <= WINDOW[1]
                check(f"{tag}: route", bool(calls) == want_ar2s)
                if not want_ar2s:
                    continue
                checked += 1
                ref_out, ref_res = _reference(x, res, w, gemma, group)
                ulps = _ulps(out, ref_out)
                check(f"{tag}: residual_out", torch.equal(res_out, ref_res))
                check(
                    f"{tag}: out",
                    (ulps > 1).float().mean().item() <= 1e-6 and ulps.max().item() <= 4,
                )
                o0 = out.clone()
                dist.broadcast(o0, 0, group=group)
                check(f"{tag}: ranks agree", torch.equal(o0, out))
        # a captured call replayed on new inputs writes the eager bytes
        if routed:
            n = (WINDOW[0] // (hidden * 2) + WINDOW[1] // (hidden * 2)) // 2
            x = torch.randn(n, hidden, device="cuda").bfloat16()
            res = torch.randn(n, hidden, device="cuda").bfloat16()
            tensor_model_parallel_fused_allreduce_rmsnorm(
                x, res, w, EPS, gemma_norm=True
            )
            torch.cuda.synchronize()
            with graph_capture() as gc:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=gc.stream):
                    g_out, g_res = tensor_model_parallel_fused_allreduce_rmsnorm(
                        x, res, w, EPS, gemma_norm=True
                    )
            gen = torch.Generator(device="cuda").manual_seed(77 + rank)
            x.copy_(torch.randn(n, hidden, device="cuda", generator=gen).bfloat16())
            graph.replay()
            torch.cuda.synchronize()
            e_out, e_res = tensor_model_parallel_fused_allreduce_rmsnorm(
                x, res, w, EPS, gemma_norm=True
            )
            check(
                f"h{hidden} graph replay cap={cap}",
                torch.equal(g_out, e_out) and torch.equal(g_res, e_res),
            )
    torch.cuda.synchronize()
    if rank == 0:
        print(f"ar2s cap={cap}: {checked} routed calls checked against the reference")
        q.put(failures)
    dist.barrier(group=group)
    dist.destroy_process_group()


def run(args, cap):
    port = 29000 + (os.getpid() + (cap or 0) // MIB) % 900
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=worker, args=(r, port, args, cap, q)) for r in range(TP)
    ]
    for p in procs:
        p.start()
    deadline = time.monotonic() + RUN_TIMEOUT_S
    failures = None
    while failures is None:
        try:
            failures = q.get(timeout=5)
        except queue.Empty:
            # A rank that trapped in a bounded flag wait (or raised) never
            # posts; rank 0 then waits in its collectives. Stop the run.
            dead = [(r, p.exitcode) for r, p in enumerate(procs) if p.exitcode]
            if dead or time.monotonic() > deadline:
                for p in procs:
                    p.terminate()
                for p in procs:
                    p.join()
                why = (
                    f"ranks exited {dead}"
                    if dead
                    else f"no result in {RUN_TIMEOUT_S} s"
                )
                raise RuntimeError(f"ar2s cap={cap}: {why}")
    for p in procs:
        p.join()
    exits = [(r, p.exitcode) for r, p in enumerate(procs) if p.exitcode]
    if exits:
        raise RuntimeError(f"ar2s cap={cap}: ranks exited {exits}")
    return failures


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--hidden", type=int, nargs="+", default=[2048, 4096, 6144, 7168, 8192]
    )
    args = ap.parse_args()
    if torch.cuda.device_count() < TP:
        print(f"ar2s: needs {TP} GPUs, skipped")
        return 0

    from aiter.jit.utils.chip_info import get_gfx_runtime

    if get_gfx_runtime() != "gfx1250":
        print("ar2s: gfx1250 only, skipped")
        return 0
    failures = []
    for cap in (None, 48 * MIB, 0):
        failures += run(args, cap)
    for f in failures:
        print("FAILED", f)
    print("ar2s: all passed" if not failures else f"ar2s: {len(failures)} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
