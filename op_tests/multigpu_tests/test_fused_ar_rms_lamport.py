# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx1250 fused allreduce + residual + RMSNorm: the Lamport one-shot kernel
(+ per-token FP8) and, above 32 MiB, the pushed two-shot kernel (ar2s).

tensor_model_parallel_fused_allreduce_rmsnorm, and with quant_type="per_token"
tensor_model_parallel_fused_allreduce_rmsnorm_quant, take the Lamport kernel up
to its size cap (TP2 16 MiB, TP4 8 MiB; AITER_CUSTOM_AR_LAMPORT_RMS_MAX_SIZE).
Candidates, all with the same (out, residual_out), and the scale with FP8 (-q 1):
  prod_route     the production entry, whatever it routes to
  lamport        CustomAllreduce.lamport_fused_ar_rms(_quant), where the route takes it
  lamport+quant  FP8: lamport_fused_ar_rms + per-token quant, the route before the
                 FP8 Lamport kernel
  car_fused      the barrier fused kernel ar_rmsnorm_gfx1250, one-stage
  car_ar+norm    custom allreduce + rmsnorm2d_fwd_with_add (+ per-token quant), the
                 route below 4 MiB before the Lamport kernel
  rccl+norm      RCCL allreduce + rmsnorm2d_fwd_with_add (+ per-token quant)
With MXFP8 out (-q 2, quant_type="mxfp8"), a table of its own: prod_route, lamport
(the MXFP8 Lamport kernel) and car_ar+norm+quant (custom allreduce,
rmsnorm2d_fwd_with_add, per_1x32_mx_quant_hip), with the bits of the Lamport
kernel against lamport_fused_ar_rms and then the quant, and those of the route
against the candidate it takes.

Correctness: every candidate against a torch reference (an error ratio of 5%,
checkAllclose's tol_err_ratio, fails), and the Lamport kernel bit for bit
against car_fused (two NaNs count as equal); with FP8 also lamport+quant, and
the bf16/fp16 output of emit_bf16. A second table runs one mixed sequence per TP
on the one shared inbox: row widths and row counts change
call to call (block a row and cluster shapes), bf16 and FP8 calls alternate,
0xffff is injected now and then, the odd ranks hold the input, residual and
weight off 16B alignment (every rank must still take the Lamport kernel), and a
CUDA graph of three sizes is replayed between eager calls. Any bit difference
fails the run.

Timing: run_perftest times kernels on one rank and adds calls of its own, which a
cross-rank collective cannot take. Instead a CUDA graph of CALLS calls is
replayed REPLAYS times back to back; median per rank, slowest rank reported.

ar2s (TP4 bf16 only): tensor_model_parallel_fused_allreduce_rmsnorm takes the
pushed two-shot kernel (CustomAllreduce.ar2s_fused_ar_rms) for inputs above 32
MiB, up to a cap by hidden (AR2S_CAPS), for hidden 4096-7168; its ring is fixed
(AITER_CUSTOM_AR_AR2S_RMS_RING_SIZE, 128 MiB a rank; 0 turns the route off). A
call through the production entry is checked for the route (ar2s or not, as
expected), and where ar2s takes it: residual_out bit for bit against the fp32
rank-order reference (summed in rank order, rounded to bf16 once, plus the
residual), out within one bf16 ulp (the kernel sums the squares in another order
than torch) but for at most 1e-6 of the values, and every rank's out the same.
  default  one case in the default group: hidden 7168, one row above 32 MiB,
           checked eager and timed in a graph.
  --full   with the default ring, hidden --ar2s-n (2048 and 8192 are not routed)
           x Gemma on / off x sizes around 32 MiB, up to 576 MiB and around the
           cap, changing from call to call (the grid and the step size with
           them), and a call captured in a CUDA graph replayed on new inputs;
           again in a group with a 24 MiB ring (a smaller grid, the ring reused
           every step behind the credit wait) and in one with the ring at 0 (the
           route off). Then the timing of the ar2s kernel and main's route (the
           entry with the ar2s context off) at each --ar2s-n x --ar2s-mib size,
           eager and in a graph (nan where a route cannot be captured: main's
           RCCL route above 64 MiB): NCALL calls on distinct inputs a round, each
           round after one untimed ar2s call and a ~2 ms GPU sleep (no rank's
           launch skew is timed), the median of AR2S_ROUNDS rounds, the slowest
           rank. "route" is what the entry takes at that size.

Arguments:
  default  one TP, the largest of 2/4 that fits (TP4 with 4 or more GPUs), bf16,
           the default -m x -n sizes at -q 0 and 1, the mixed sequence and the
           ar2s case: one process group (what CI runs). gfx1250 only.
  --full   TP2 and TP4 (those that fit) and bf16 and fp16, one process group per
           (dtype, TP), and the ar2s groups above.
  -t / -d given explicitly override the above; -m / -n / -q are swept inside the
  group as before.
  Example: python3 op_tests/multigpu_tests/test_fused_ar_rms_lamport.py -t 2 4 -q 0
  ar2s timing only (the PR #9454 tables):
    python3 op_tests/multigpu_tests/test_fused_ar_rms_lamport.py --full -t 4 -d bf16
        -m --ar2s-n 4096 6144 7168 --ar2s-mib 32.25 64.5 96 144 192 288 384 576 1024
"""

import argparse
import itertools
import os
import statistics
from multiprocessing import Pool, set_start_method

import pandas as pd
import torch
import torch.distributed as dist

import aiter
from aiter import dtypes
from aiter.dist.ar_rms_quant import GROUP_QUANTS
from aiter.dist.communication_op import (
    tensor_model_parallel_fused_allreduce_rmsnorm,
    tensor_model_parallel_fused_allreduce_rmsnorm_quant,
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
from aiter.ops.quant import per_1x32_mx_quant_hip
from aiter.test_common import (
    add_multigpu_args,
    checkAllclose,
    resolve_multigpu_args,
)

SUPPORTED_GFX = ["gfx1250"]
EPS = 1e-6
CALLS = 10
REPLAYS = 20
# (n, m) of the mixed sequence: hidden 256 to 8192 in whole waves of packs, row
# counts on both sides of the CU count (256), where a row stops being a cluster
STRESS_NS = [2048, 7168, 256, 4096, 6144, 8192, 5120]
STRESS_MS = [1, 300, 3, 255, 256, 17, 1]
GRAPH_CASES = [(7168, 4), (4096, 300), (2048, 64)]
# (n, m) of the MXFP8 check: 2880 is a row that is not whole waves of packs
MXFP8_CASES = [(2880, 1), (2880, 168), (2880, 513), (7168, 64), (6144, 192)]

MIB = 1 << 20
AR2S_RING_ENV = "AITER_CUSTOM_AR_AR2S_RMS_RING_SIZE"
AR2S_RING = 128 * MIB  # the default ring a rank
AR2S_MIN_BYTES = 32 * MIB  # ar2s takes bf16 inputs above this at TP4
# ... up to this many bytes, by hidden (stated here, not imported, so a change of
# the routing table fails): (smallest hidden, cap); a hidden takes the cap of the
# largest one at or below it
AR2S_CAPS = ((4096, 336 * MIB), (4608, 528 * MIB), (5120, 1024 * MIB))
AR2S_HIDDEN = (4096, 7168)  # the hidden sizes it is gated to (multiples of 256)
AR2S_SIZES = (288 * MIB, 576 * MIB)  # larger sizes --full checks
AR2S_CI_N = 7168  # the default run's case: one row above 32 MiB at this hidden
AR2S_NS = [2048, 4096, 6144, 7168, 8192]  # --full checks these hidden sizes
AR2S_MIB = [32.25, 96, 288]  # and times these sizes (MiB a rank)
NCALL = 10  # ar2s timing: calls a round, on distinct inputs (fewer when large)
AR2S_ROUNDS = 5


def make_inputs(tp, rank, seed, m, n, dtype, nan=False):
    """Every rank makes the inputs of all ranks, so each can build the reference.
    The residual and weight are the same on all ranks, as in a TP model."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    xs = torch.randn((tp, m, n), dtype=torch.float32, device="cuda", generator=g)
    xs = xs.to(dtype)
    residual = torch.randn((m, n), dtype=torch.float32, device="cuda", generator=g)
    residual = residual.to(dtype)
    weight = torch.randn((n,), dtype=torch.float32, device="cuda", generator=g)
    weight = weight.to(dtype)
    if nan:
        # 0xffff is the inbox sentinel: it must not hang, its row is NaN
        xs[0].view(torch.int16)[m // 2, n // 3] = -1
    return xs[rank].contiguous(), xs, residual, weight


def run_torch(xs, residual, weight, eps):
    """Rank-order fp32 sum, rounded to the dtype, then add + RMSNorm in fp32."""
    acc = xs[0].to(dtypes.fp32)
    for r in range(1, xs.shape[0]):
        acc = acc + xs[r].to(dtypes.fp32)
    x = acc.to(xs.dtype).to(dtypes.fp32) + residual.to(dtypes.fp32)
    res_out = x.to(xs.dtype)
    inv_rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    out = (x * inv_rms * weight.to(dtypes.fp32)).to(xs.dtype)
    return out, res_out


def offset_view(t):
    """t's values one element into a fresh storage, so off 16B alignment."""
    storage = torch.empty(t.numel() + 1, dtype=t.dtype, device=t.device)
    return storage[1:].view(t.shape).copy_(t)


_BITS = {1: torch.int8, 2: torch.int16, 4: torch.int32}


def bit_mismatch(a, b):
    """Elements whose bits differ; two NaNs count as equal."""
    assert a.shape == b.shape and a.dtype == b.dtype, (a.shape, a.dtype, b.dtype)
    bits = _BITS[a.element_size()]
    same = (a.view(bits) == b.view(bits)) | (
        torch.isnan(a.float()) & torch.isnan(b.float())
    )
    return int((~same).sum().item())


def pair_mismatch(got, want):
    """The most elements whose bits differ in any output: (out, residual_out),
    and the scale (and the bf16/fp16 output) with FP8."""
    assert len(got) == len(want)
    return max(bit_mismatch(g, w) for g, w in zip(got, want))


def route(quant):
    if quant:
        return lambda x, residual, weight: (
            tensor_model_parallel_fused_allreduce_rmsnorm_quant(
                x, residual, weight, EPS, quant_type="per_token"
            )
        )
    return lambda x, residual, weight: tensor_model_parallel_fused_allreduce_rmsnorm(
        x, residual, weight, EPS
    )


def route_ref(ca, x, residual, weight, quant):
    """What the production route must give bit for bit: car_fused, or the
    two-shot all-reduce and then RMSNorm where the route is those two calls
    (lamport_ar_rms_two_shot)."""
    if ca.lamport_ar_rms_two_shot(x):
        return norm_with_add(ca.custom_all_reduce(x), residual, weight, quant)
    return car_fused(ca, x, residual, weight, quant)


def route_mismatch(ca, x, residual, weight, quant, want):
    """Bits of the production route off route_ref, and where the route is not
    the Lamport kernel, of that kernel off want, the car_fused result."""
    worst = pair_mismatch(
        route(quant)(x, residual, weight), route_ref(ca, x, residual, weight, quant)
    )
    if ca.lamport_ar_rms_two_shot(x):
        if quant:
            kernel = ca.lamport_fused_ar_rms_quant(x, residual, weight, EPS)
        else:
            kernel = ca.lamport_fused_ar_rms(x, residual, weight, EPS)
        worst = max(worst, pair_mismatch(kernel, want))
    return worst


def car_fused(ca, x, residual, weight, quant=False):
    if quant:
        return ca.custom_fused_ar_rms_quant(x, residual, weight, EPS, use_1stage=True)
    return ca.custom_fused_ar_rms(x, residual, weight, EPS, use_1stage=True)


def per_token_quant(out, res_out):
    q, scale = aiter.get_hip_quant(aiter.QuantType.per_Token)(
        out, quant_dtype=dtypes.fp8
    )
    return q, res_out, scale


def norm_with_add(ar, residual, weight, quant=False):
    out = torch.empty_like(ar)
    res_out = torch.empty_like(ar)
    aiter.rmsnorm2d_fwd_with_add(out, ar, residual, res_out, weight, EPS, False, 0)
    return per_token_quant(out, res_out) if quant else (out, res_out)


def make_candidates(ca, x, residual, weight, rccl_buf, quant):
    group = get_tp_group().device_group
    prod = route(quant)
    cands = {"prod_route": lambda: prod(x, residual, weight)}
    if ca.can_lamport_ar_rms(x, residual, weight, x.shape[-1]):
        if quant:
            cands["lamport"] = lambda: ca.lamport_fused_ar_rms_quant(
                x, residual, weight, EPS
            )
            cands["lamport+quant"] = lambda: per_token_quant(
                *ca.lamport_fused_ar_rms(x, residual, weight, EPS)
            )
        else:
            cands["lamport"] = lambda: ca.lamport_fused_ar_rms(x, residual, weight, EPS)
    # the Gluon kernel the route takes with AITER_GLUON_FUSED_AR=1 (4 ranks)
    comm = get_tp_group().device_communicator
    if comm.gluon_ar_plain is not None and x.dtype == torch.bfloat16:
        from aiter.ops.triton.comms.all_reduce import (
            all_reduce_rmsnorm_per_token_quant,
            norm_fits,
        )

        if norm_fits(*x.shape, comm.gluon_ar_plain[1]):
            ar = (get_tp_group().cpu_group, *comm.gluon_ar_plain)
            cands["gluon"] = lambda: all_reduce_rmsnorm_per_token_quant(
                x, residual, weight, EPS, False, quant, *ar
            )
    cands["car_fused"] = lambda: car_fused(ca, x, residual, weight, quant)
    cands["car_ar+norm"] = lambda: norm_with_add(
        ca.custom_all_reduce(x), residual, weight, quant
    )
    # in place on its own buffer, as a model reduces its GEMM output; the buffer
    # keeps growing over the graph replays, which does not change the time
    cands["rccl+norm"] = lambda: (
        dist.all_reduce(rccl_buf, group=group),
        norm_with_add(rccl_buf, residual, weight, quant),
    )[1]
    return cands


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


def test_case(ca, tp, rank, m, n, dtype, quant):
    """One (m, n): every candidate's error and time, Lamport bits vs car_fused."""
    x, xs, residual, weight = make_inputs(tp, rank, n * 1000 + m, m, n, dtype)
    ref = run_torch(xs, residual, weight, EPS)
    rccl_buf = x.clone()
    cands = make_candidates(ca, x, residual, weight, rccl_buf, quant)
    base = car_fused(ca, x, residual, weight, quant)
    # traffic of the op on one rank: input, residual, weight in; out, residual
    # out and the FP8 scales out
    es = x.element_size()
    nbytes = (3 * m * n + n) * es + (m * n + 4 * m if quant else m * n * es)
    ret = {"tp": tp, "m": m, "n": n, "quant": quant, "KB": m * n * es / 1024}
    diff = -1
    if "lamport" in cands:
        diff = pair_mismatch(cands["lamport"](), base)
        if quant:
            diff = max(diff, pair_mismatch(cands["lamport+quant"](), base))
            got = ca.lamport_fused_ar_rms_quant(
                x, residual, weight, EPS, emit_bf16=True
            )
            want = ca.custom_fused_ar_rms_quant(
                x, residual, weight, EPS, use_1stage=True, emit_bf16=True
            )
            diff = max(diff, pair_mismatch(got, want))
    ret["lamport bitdiff"] = diff
    # FP8: the dequantized out is within half a code (2^-4) of the reference
    tol = {"rtol": 0.07, "atol": 1e-2} if quant else {}
    for name, fn in cands.items():
        rccl_buf.copy_(x)
        got = fn()
        out = got[0].float() * got[2] if quant else got[0].float()
        ret[f"{name} err"] = max(
            checkAllclose(ref[0].float(), out, printLog=False, **tol),
            checkAllclose(ref[1].float(), got[1].float(), printLog=False),
        )
    for name, fn in cands.items():
        us = time_graph(fn)
        ret[f"{name} us"] = us
        ret[f"{name} TB/s"] = nbytes / us / 1e6
    return ret


def mxfp8_quant(out, res_out):
    spec = GROUP_QUANTS["mxfp8"]
    q, scale = per_1x32_mx_quant_hip(
        out, quant_dtype=spec.quant_dtype, scale_type=spec.scale_dtype
    )
    return q, res_out, scale


def test_mxfp8_case(ca, tp, rank, m, n, dtype):
    """One (m, n) with MXFP8 out: every candidate's time, the Lamport kernel's
    bits vs lamport_fused_ar_rms and then the quant, the route's vs the candidate
    it takes (-1: a route that is neither)."""
    x, _, residual, weight = make_inputs(tp, rank, n * 1000 + m, m, n, dtype)
    cands = {
        "prod_route": lambda: tensor_model_parallel_fused_allreduce_rmsnorm_quant(
            x, residual, weight, EPS, quant_type="mxfp8"
        )
    }
    lamport = ca.should_lamport_ar_rms(x, residual, weight, n)
    two_shot = lamport and ca.lamport_ar_rms_two_shot(x)
    if lamport:
        cands["lamport"] = lambda: ca.lamport_fused_ar_rms_quant(
            x, residual, weight, EPS, quant=GROUP_QUANTS["mxfp8"]
        )
    cands["car_ar+norm+quant"] = lambda: mxfp8_quant(
        *norm_with_add(ca.custom_all_reduce(x), residual, weight)
    )
    ret = {"tp": tp, "m": m, "n": n, "quant": 2, "KB": m * n * x.element_size() / 1024}
    ret["two_shot"] = two_shot
    ret["lamport bitdiff"] = ret["prod_route bitdiff"] = -1
    if lamport:
        ret["lamport bitdiff"] = pair_mismatch(
            cands["lamport"](),
            mxfp8_quant(*ca.lamport_fused_ar_rms(x, residual, weight, EPS)),
        )
        taken = "car_ar+norm+quant" if two_shot else "lamport"
        ret["prod_route bitdiff"] = pair_mismatch(cands["prod_route"](), cands[taken]())
    for name, fn in cands.items():
        ret[f"{name} us"] = time_graph(fn)
    return ret


def check_mixed_sequence(ca, tp, rank, dtype):
    """Shapes and bf16/FP8 change call to call on the one inbox, eager and in a
    graph, against car_fused bit for bit. Returns the worst mismatch and the
    calls checked."""
    max_bytes = ca._lamport_max_bytes
    worst, calls = 0, 0

    def check(seed, m, n, quant, nan=False):
        nonlocal worst, calls
        x, _, residual, weight = make_inputs(tp, rank, seed, m, n, dtype, nan=nan)
        assert ca.should_lamport_ar_rms(x, residual, weight, n), (m, n)
        want = car_fused(ca, x, residual, weight, quant)
        worst = max(worst, route_mismatch(ca, x, residual, weight, quant, want))
        calls += 1

    # the largest row count of each width that fits the cap, then the sequence;
    # the second pass flips which calls are FP8
    cases = [(n, max_bytes // (n * dtype.itemsize)) for n in STRESS_NS]
    cases += list(zip(STRESS_NS, STRESS_MS))
    for i, (n, m) in enumerate(cases * 2):
        check(i, m, n, (i + i // len(cases)) % 2 == 1, nan=i % 3 == 0)

    # MXFP8 out: the bytes of the bf16 Lamport output, then per_1x32_mx_quant_hip
    for n, m in MXFP8_CASES:
        x, _, residual, weight = make_inputs(tp, rank, 5000 + n + m, m, n, dtype)
        assert ca.can_lamport_ar_rms(x, residual, weight, n), (m, n)
        got = ca.lamport_fused_ar_rms_quant(
            x, residual, weight, EPS, quant=GROUP_QUANTS["mxfp8"]
        )
        y, res_out = ca.lamport_fused_ar_rms(x, residual, weight, EPS)
        q, scale = per_1x32_mx_quant_hip(
            y, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
        )
        worst = max(worst, pair_mismatch(got, (q, res_out, scale)))
        calls += 1

    # MXFP8 needs whole groups of 32: hidden 40 is rejected before a launch
    x, _, residual, weight = make_inputs(tp, rank, 5040, 1, 40, dtype)
    try:
        ca.lamport_fused_ar_rms_quant(
            x, residual, weight, EPS, quant=GROUP_QUANTS["mxfp8"]
        )
    except RuntimeError as e:
        assert "multiple of 32" in str(e), e
    else:
        raise AssertionError("MXFP8 took hidden 40")

    # the odd ranks' operands one element into their storage: every rank must
    # still take the Lamport kernel, the odd ones copying them first; car_fused
    # gets the aligned originals
    for (n, m), quant in itertools.product(zip(STRESS_NS, STRESS_MS), (False, True)):
        x, _, residual, weight = make_inputs(tp, rank, 9000 + n, m, n, dtype)
        want = car_fused(ca, x, residual, weight, quant)
        if rank % 2:
            x, residual, weight = (offset_view(t) for t in (x, residual, weight))
        assert ca.should_lamport_ar_rms(x, residual, weight, n), (m, n)
        worst = max(worst, route_mismatch(ca, x, residual, weight, quant, want))
        calls += 1

    # a graph of three sizes, bf16 and FP8, replayed between eager calls of
    # other sizes
    graph_cases = list(itertools.product(GRAPH_CASES, (False, True)))
    graph_in = [
        make_inputs(tp, rank, 7000 + n, m, n, dtype) for (n, m), _ in graph_cases
    ]
    want = [
        route_ref(ca, x, res, w, quant)
        for (x, _, res, w), (_, quant) in zip(graph_in, graph_cases)
    ]
    if rank % 2:  # unaligned operands inside the graph as well
        x, xs, res, w = graph_in[0]
        graph_in[0] = (offset_view(x), xs, offset_view(res), offset_view(w))
    graph = torch.cuda.CUDAGraph()
    with graph_capture() as gc, torch.cuda.graph(graph, stream=gc.stream):
        graph_out = [
            route(quant)(x, res, w)
            for (x, _, res, w), (_, quant) in zip(graph_in, graph_cases)
        ]
    for i in range(4):
        graph.replay()
        torch.cuda.synchronize()
        for got, w in zip(graph_out, want):
            worst = max(worst, pair_mismatch(got, w))
            calls += 1
        n, m = cases[i % len(cases)]
        check(100 + i, m, n, i % 2 == 1)
    graph.reset()
    return {"tp": tp, "calls": calls, "max bitdiff": worst}


def ar2s_cap(n):
    return max((c for h, c in AR2S_CAPS if n >= h), default=0)


def ar2s_routed(n, nbytes):
    """Whether the entry takes ar2s for bf16 [*, n] of nbytes at TP4."""
    in_gate = AR2S_HIDDEN[0] <= n <= AR2S_HIDDEN[1]
    return in_gate and AR2S_MIN_BYTES < nbytes <= ar2s_cap(n)


def ar2s_rows(n):
    """Row counts around 32 MiB, above it and around the hidden's cap, in an
    order that changes the size (the grid and the step size) from call to call."""
    row = n * 2
    lo, mid, hi = (b // row for b in (AR2S_MIN_BYTES, *AR2S_SIZES))
    cap = ar2s_cap(n) // row
    if 0 < cap < hi:  # the cap is within reach: just at it and one row over
        return [lo + 1, mid, lo, cap, (lo + mid) // 2 + 3, cap + 1, lo + 1]
    return [lo + 1, mid, lo, (lo + mid) // 2 + 3, hi + 1, lo + 1]


def ar2s_reference(xs, residual, weight, gemma):
    """The rank-order fp32 sum rounded to bf16 once, plus the residual in fp32;
    RMSNorm of the rounded residual_out (Gemma: weight + 1)."""
    acc = xs[0].float()
    for r in range(1, xs.shape[0]):
        acc += xs[r].float()
    res_out = (acc.to(xs.dtype).float() + residual.float()).to(xs.dtype)
    del acc
    x = res_out.float()
    inv_rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
    w = weight.float() + 1.0 if gemma else weight.float()
    return (x * (inv_rms * w)).to(xs.dtype), res_out


def ulps(a, b):
    """bf16 distance of a and b, element by element."""
    ia = a.contiguous().view(torch.int16).to(torch.int32)
    ib = b.contiguous().view(torch.int16).to(torch.int32)
    ia = torch.where(ia < 0, -32768 - ia, ia)
    ib = torch.where(ib < 0, -32768 - ib, ib)
    return (ia - ib).abs()


def ar2s_check(tp, rank, m, n, gemma, on, calls, seed, graph=False):
    """One call of the production entry at bf16 (m, n): the route, and where
    ar2s takes it the values against ar2s_reference and every rank's out the
    same. graph: the call is captured in a CUDA graph, then replayed on new
    inputs. calls counts the ar2s calls."""
    x, xs, residual, weight = make_inputs(tp, rank, seed, m, n, dtypes.bf16)

    def fn():
        return tensor_model_parallel_fused_allreduce_rmsnorm(
            x, residual, weight, EPS, gemma_norm=gemma
        )

    del calls[:]
    if graph:
        fn()  # warm up, as before a model's capture
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with graph_capture() as gc, torch.cuda.graph(g, stream=gc.stream):
            out, res_out = fn()
        new, xs, _, _ = make_inputs(tp, rank, seed + 1, m, n, dtypes.bf16)
        x.copy_(new)
        g.replay()
        torch.cuda.synchronize()
        g.reset()
    else:
        out, res_out = fn()
    want = on and ar2s_routed(n, m * n * 2)
    row = {
        "mode": "graph" if graph else "eager",
        "n": n,
        "m": m,
        "MiB": round(m * n * 2 / MIB, 2),
        "gemma": gemma,
        "ar2s": bool(calls),
        "route ok": bool(calls) == want,
        "res bitdiff": 0,
        "out >1ulp": 0,
        "max ulp": 0,
        "rank bitdiff": 0,
    }
    if want:
        ref_out, ref_res = ar2s_reference(xs, residual, weight, gemma)
        u = ulps(out, ref_out)
        row["res bitdiff"] = bit_mismatch(res_out, ref_res)
        row["out >1ulp"] = int((u > 1).sum().item())
        row["max ulp"] = int(u.max().item())
        out0 = out.clone()
        dist.broadcast(out0, src=0, group=get_tp_group().device_group)
        row["rank bitdiff"] = bit_mismatch(out0, out)
    return row


def ar2s_bad(r):
    return (
        not r["route ok"]
        or not r["ring ok"]
        or r["res bitdiff"]
        or r["rank bitdiff"]
        or r["max ulp"] > 4
        or r["out >1ulp"] > r["m"] * r["n"] * 1e-6
    )


def time_calls(fn, sync, calls, sleep_cycles):
    """us a call of fn over calls (eager, and replayed in one CUDA graph: nan
    unless every rank captured it): the median of AR2S_ROUNDS rounds, the
    slowest rank. A round starts after one sync call, which every rank leaves
    together, and a GPU sleep that gives the host time to queue the calls."""
    group = get_tp_group().device_group
    for _ in range(2):  # warm up, as before a model's capture
        fn(*calls[0])
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    try:
        with graph_capture() as gc, torch.cuda.graph(graph, stream=gc.stream):
            for c in calls:
                fn(*c)
    except Exception:  # noqa: BLE001 -- main's RCCL route does not capture
        graph = None
    torch.cuda.synchronize()
    ok = torch.tensor([int(graph is not None)], device="cuda")
    dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)

    def timed(run_calls):
        sync(*calls[0])
        torch.cuda._sleep(sleep_cycles)
        e0.record()
        run_calls()
        e1.record()
        torch.cuda.synchronize()
        return e0.elapsed_time(e1) * 1000 / len(calls)

    modes = {"us": lambda: [fn(*c) for c in calls]}
    if ok.item():
        modes["graph us"] = graph.replay
    out = {"us": float("nan"), "graph us": float("nan")}
    for m, run_calls in modes.items():
        t = statistics.median(timed(run_calls) for _ in range(AR2S_ROUNDS))
        t = torch.tensor([t], device="cuda")
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)
        out[m] = t.item()
    return out


def ar2s_timing(ca, rank, ns, mibs):
    """The ar2s kernel and main's route (the entry with the ar2s context off),
    eager and in a graph, at each (hidden, size); see the module docstring."""
    ctx = ca._ar2s_ctx

    def ar2s(x, residual, weight):
        return ca.ar2s_fused_ar_rms(x, residual, weight, EPS, True)

    def main_route(x, residual, weight):
        ca._ar2s_ctx = 0
        try:
            return tensor_model_parallel_fused_allreduce_rmsnorm(
                x, residual, weight, EPS, gemma_norm=True
            )
        finally:
            ca._ar2s_ctx = ctx

    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    torch.cuda._sleep(1000)
    e0.record()
    torch.cuda._sleep(1000000)
    e1.record()
    torch.cuda.synchronize()
    sleep_cycles = int(1000000 * 2.0 / max(e0.elapsed_time(e1), 1e-3))  # ~2 ms
    rows = []
    for n, mib in itertools.product(ns, mibs):
        m = int(mib * MIB) // (n * 2)
        nbytes = m * n * 2
        g = torch.Generator(device="cuda").manual_seed(rank * 1000 + m)
        gr = torch.Generator(device="cuda").manual_seed(m)
        weight = torch.randn(n, device="cuda", generator=gr).bfloat16()
        calls = [
            (
                torch.randn(m, n, device="cuda", generator=g).bfloat16(),
                torch.randn(m, n, device="cuda", generator=gr).bfloat16(),
                weight,
            )
            for _ in range(max(2, min(NCALL, 1536 * MIB // nbytes)))
        ]
        row = {"n": n, "MiB": round(nbytes / MIB, 2)}
        row["route"] = "ar2s" if ar2s_routed(n, nbytes) else "main"
        traffic = 4 * nbytes + n * 2  # in, residual, weight in; out, residual out
        for name, fn in (("ar2s", ar2s), ("main", main_route)):
            us = time_calls(fn, ar2s, calls, sleep_cycles)
            for k, t in us.items():
                row[f"{name} {k}"] = t
            row[f"{name} TB/s"] = traffic / us["us"] / 1e6
        rows.append(row)
        del calls
        torch.cuda.empty_cache()
    return rows


def run_ar2s(ca, tp, rank, cfg):
    """The ar2s checks of one process group with a ring of cfg["ring"] bytes (0:
    off), and its timing: the default run's one case timed in a graph, --full's
    cases and cfg["mib"] timing. Returns (checks, times)."""
    on = bool(ca._ar2s_ctx)
    ring_ok = on == (cfg["ring"] > 0) and (
        not on or ca._pool["ar2s"].max_size == cfg["ring"]
    )
    calls = []
    if on:
        kernel = ca.ar2s_fused_ar_rms

        def counted(*a, **k):
            calls.append(1)
            return kernel(*a, **k)

        ca.ar2s_fused_ar_rms = counted
    checks, times = [], []
    try:
        if not cfg["full"]:
            n, m = AR2S_CI_N, AR2S_MIN_BYTES // (AR2S_CI_N * 2) + 1
            checks.append(ar2s_check(tp, rank, m, n, False, on, calls, 1))
            x, _, residual, weight = make_inputs(tp, rank, 2, m, n, dtypes.bf16)
            us = time_graph(
                lambda: tensor_model_parallel_fused_allreduce_rmsnorm(
                    x, residual, weight, EPS
                )
            )
            traffic = 4 * m * n * 2 + n * 2  # as in ar2s_timing
            times.append(
                {
                    "n": n,
                    "m": m,
                    "MiB": round(m * n * 2 / MIB, 2),
                    "prod_route us": us,
                    "prod_route TB/s": traffic / us / 1e6,
                }
            )
        else:
            for n, gemma in itertools.product(cfg["ns"], (True, False)):
                for i, m in enumerate(ar2s_rows(n)):
                    checks.append(
                        ar2s_check(tp, rank, m, n, gemma, on, calls, n + 8 * i)
                    )
                if gemma and on and AR2S_HIDDEN[0] <= n <= AR2S_HIDDEN[1]:
                    lo, mid = AR2S_MIN_BYTES // (n * 2), AR2S_SIZES[0] // (n * 2)
                    m = (lo + mid) // 2
                    checks.append(
                        ar2s_check(tp, rank, m, n, gemma, on, calls, 77, graph=True)
                    )
    finally:
        if on:
            del ca.ar2s_fused_ar_rms  # the instance attribute: back to the method
    if cfg["full"] and on and cfg["mib"]:
        times = ar2s_timing(ca, rank, cfg["ns"], cfg["mib"])
    checks = [{"ring MiB": cfg["ring"] // MIB, **r, "ring ok": ring_ok} for r in checks]
    return checks, times


def worker(tp, rank, cfg, init_method):
    os.environ.update(cfg["env"])
    torch.cuda.set_device(rank)
    set_custom_all_reduce(True)
    init_distributed_environment(
        world_size=tp, rank=rank, distributed_init_method=init_method
    )
    ensure_model_parallel_initialized(tp, 1)
    ca = get_tp_group().device_communicator.ca_comm
    assert ca is not None and not ca.disabled, "custom allreduce is disabled"
    dist.all_reduce(torch.zeros(1, device="cuda"), group=get_tp_group().device_group)

    dtype = cfg["dtype"]
    rows = [
        (
            test_mxfp8_case(ca, tp, rank, m, n, dtype)
            if quant == 2
            else test_case(ca, tp, rank, m, n, dtype, quant)
        )
        for quant, n, m in itertools.product(cfg["quants"], cfg["ns"], cfg["ms"])
    ]
    # not with AITER_GLUON_FUSED_AR=1: the Gluon kernel of the power-of-2 hidden
    # sizes serves one hidden size a process
    gluon = get_tp_group().device_communicator.gluon_ar is not None
    mixed = {}
    if cfg["mixed"] and ca._lamport_max_bytes > 0 and not gluon:
        mixed = check_mixed_sequence(ca, tp, rank, dtype)
    ar2s = run_ar2s(ca, tp, rank, cfg["ar2s"]) if cfg["ar2s"] else ([], [])

    torch.cuda.synchronize()
    get_tp_group().barrier()
    destroy_model_parallel()
    destroy_distributed_environment()
    return rows, mixed, *ar2s


def merge_ranks(per_rank):
    """Slowest rank's time and the worst error of any rank, case by case."""
    merged = []
    for cells in zip(*per_rank):
        row = dict(cells[0])
        for k in row:
            if k.endswith((" us", " err", "bitdiff", "ulp")):
                row[k] = max(c[k] for c in cells)
            elif k.endswith(" TB/s"):
                row[k] = min(c[k] for c in cells)
            elif k.endswith(" ok"):
                row[k] = all(c[k] for c in cells)
        merged.append(row)
    return merged


def run_tp(tp, cfg, timeout=3600):
    init_method = get_distributed_init_method(get_ip(), get_open_port())
    with Pool(processes=tp) as pool:
        jobs = [pool.apply_async(worker, (tp, r, cfg, init_method)) for r in range(tp)]
        # a protocol bug hangs instead of failing
        results = [j.get(timeout=timeout) for j in jobs]
    rows = merge_ranks([r[0] for r in results])
    mixed = merge_ranks([[r[1]] for r in results])[0] if results[0][1] else None
    ar2s_checks = merge_ranks([r[2] for r in results])
    ar2s_times = merge_ranks([r[3] for r in results])
    return rows, mixed, ar2s_checks, ar2s_times


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "lamport fused ar + rmsnorm unsupported on %s; skipping",
            get_gfx_runtime(),
        )
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description=__doc__,
    )
    add_multigpu_args(parser, tp_choices=(2, 4), dtypes=("bf16", "fp16"))
    parser.add_argument(
        "-m", type=int, nargs="*", default=[1, 4, 16, 64, 128, 256, 512, 1024]
    )
    # 2880: a row that is not whole waves of 16B packs (360 packs)
    parser.add_argument(
        "-n", type=int, nargs="*", default=[2048, 2880, 4096, 7168, 8192]
    )
    parser.add_argument(
        "-q",
        "--quant",
        type=int,
        nargs="*",
        choices=[0, 1, 2],
        default=[0, 1],
        help="0: bf16/fp16 out, 1: per-token FP8 out, 2: MXFP8 out",
    )
    parser.add_argument(
        "--ar2s-n",
        type=int,
        nargs="*",
        default=AR2S_NS,
        help="--full: the hidden sizes of the ar2s checks and timing",
    )
    parser.add_argument(
        "--ar2s-mib",
        type=float,
        nargs="*",
        default=AR2S_MIB,
        help="--full: the sizes the ar2s timing runs, MiB a rank (none: no timing)",
    )
    args = parser.parse_args()
    ngpus = torch.cuda.device_count()
    tps, dts = resolve_multigpu_args(args)

    set_start_method("spawn", force=True)
    bad = []
    ar2s_checks, ar2s_times = [], []
    # the ar2s ring sizes to run (TP4 bf16): the default, then with --full a
    # 24 MiB ring and none, each in a group of its own
    ar2s_rings = [AR2S_RING] + ([24 * MIB, 0] if args.full else [])
    for dtype in dts:
        rows, mixed = [], []
        for tp in tps:
            if tp > ngpus:
                aiter.logger.warning("tp%d needs %d GPUs, have %d", tp, tp, ngpus)
                continue
            ar2s = tp == 4 and dtype == dtypes.bf16
            for ring in ar2s_rings if ar2s else [None]:
                extra = ring is not None and ring != AR2S_RING
                cfg = {
                    "env": {AR2S_RING_ENV: str(ring)} if extra else {},
                    "dtype": dtype,
                    "ms": [] if extra else args.m,
                    "ns": [] if extra else args.n,
                    "quants": [q if q == 2 else bool(q) for q in args.quant],
                    "mixed": not extra,
                    "ar2s": None,
                }
                if ar2s:
                    cfg["ar2s"] = {
                        "full": args.full,
                        "ring": ring,
                        "ns": args.ar2s_n,
                        "mib": [] if extra else args.ar2s_mib,
                    }
                npoints = len(args.ar2s_n) * len(args.ar2s_mib) if args.full else 0
                res = run_tp(tp, cfg, timeout=3600 + 60 * npoints)
                tp_rows, tp_mixed, tp_ar2s_checks, tp_ar2s_times = res
                rows += tp_rows
                if tp_mixed:
                    mixed.append(tp_mixed)
                ar2s_checks += tp_ar2s_checks
                ar2s_times += tp_ar2s_times
        for quant in sorted({r["quant"] for r in rows}):
            df = pd.DataFrame([r for r in rows if r["quant"] == quant])
            aiter.logger.info(
                "lamport fused ar + rmsnorm%s %s summary (markdown):\n%s",
                ("", " + per-token FP8", " + MXFP8")[int(quant)],
                dtype,
                df.drop(columns="quant").to_markdown(index=False, floatfmt=".3g"),
            )
        if mixed:
            aiter.logger.info(
                "lamport fused ar + rmsnorm %s mixed sequence (markdown):\n%s",
                dtype,
                pd.DataFrame(mixed).to_markdown(index=False),
            )
        bad += [r for r in rows if r["lamport bitdiff"] > 0]
        bad += [r for r in rows if r.get("prod_route bitdiff", 0) > 0]
        # an error ratio at checkAllclose's tol_err_ratio fails, as it does there
        bad += [r for r in rows if any(r[k] >= 0.05 for k in r if k.endswith(" err"))]
        bad += [r for r in mixed if r["max bitdiff"] > 0]
    if ar2s_checks:
        aiter.logger.info(
            "ar2s (two-shot AR + RMSNorm, TP4 bf16) checks (markdown):\n%s",
            pd.DataFrame(ar2s_checks).to_markdown(index=False),
        )
    if ar2s_times:
        aiter.logger.info(
            "ar2s (two-shot AR + RMSNorm, TP4 bf16) timing (markdown):\n%s",
            pd.DataFrame(ar2s_times).to_markdown(index=False, floatfmt=".4g"),
        )
    bad += [r for r in ar2s_checks if ar2s_bad(r)]
    assert not bad, f"off the reference, or the Lamport kernel off car_fused: {bad}"


if __name__ == "__main__":
    main()
