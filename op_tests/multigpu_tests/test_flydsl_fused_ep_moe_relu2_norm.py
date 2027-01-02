# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Fused expert-parallel ReLU² MoE with per-expert output RMSNorm (FlyDSL, gfx950) vs a torch reference::

    python3 op_tests/multigpu_tests/test_flydsl_fused_ep_moe_relu2_norm.py            # CI: 8 ranks, core cases
    python3 op_tests/multigpu_tests/test_flydsl_fused_ep_moe_relu2_norm.py --full     # + 33 experts, fp8 return, 2/4 ranks
    python3 op_tests/multigpu_tests/test_flydsl_fused_ep_moe_relu2_norm.py --bitwise-ref  # + bitwise vs amd-kernels
    python3 op_tests/multigpu_tests/test_flydsl_fused_ep_moe_relu2_norm.py --trap-check   # + a lone launch traps
    python3 op_tests/multigpu_tests/test_flydsl_fused_ep_moe_relu2_norm.py --stress       # + replays beside a GEMM

One process per GPU. Every case checks, on every rank: the output against the reference over the sampled tokens of
the rank (cosine >= 0.99999 over the output, each row >= 0.9999, unrouted tokens exactly zero, no NaN), two runs
bitwise equal, a run after other tokens on the same routes bitwise equal to the first, a CUDA graph replay on new
inputs bitwise equal to the eager run, and that nothing compiles after ``warm_up``. Each row also reports the graph
replay time (us per call, max over ranks) and its TFLOPS. Before the cases: every malformed input of
``check_rejections`` raises ValueError; a malformed input on one rank only raises there while its peers return their
usual output bitwise (the rejecting rank takes its part of the call as an idle rank), and the next call is right; a
call after ``close()`` raises. Skips without enough gfx950 GPUs.

The forward-progress fallbacks (a wait that gives up helps: takes a role, pops another queue, holds its GEMM2 item
back) are checked by a second op built with ``help_polls=1``, so they run all the time: on 8 ranks its output at every
token tier (``FALLBACK_CASES``), eager and graph replay, must be bitwise that of the default op; ``help_polls`` 0 is
rejected on every rank.

``--stress [REPLAYS]`` (8 ranks, opt-in: about 10 minutes) checks forward progress when the launch is not wholly
resident: per case of ``STRESS_CASES``, CUDA graphs of 4 input sets replayed ``REPLAYS`` (default 5000) times in turn,
before about half of them a bf16 8192^3 GEMM on a second stream of the same GPU (it holds CUs while the launch
starts) and before every one a random 0 to ~100 us sleep (the ranks reach the flags in a different order each time).
Every replay's output must be bitwise the eager output of its set, and a case that does not finish within
``stress_case_timeout(REPLAYS)`` fails as a hang (the processes are killed). An earlier revision of the kernel, whose
waits needed every workgroup of the launch resident, hung under this kind of load at 8 tokens per rank.

``--trap-check`` (2 ranks, its own processes) builds the op with a 5 s spin limit and calls it on rank 0 alone: rank
0's launch must trap (its process dies with a GPU exception) instead of hanging.

``--bitwise-ref [MODULE]`` (8 ranks; needs the amd-kernels package this op is ported from, default
``REF_HOST``) also runs that package's op on the same inputs and weights at every token-count tier, routing skew,
MXFP8 and bf16 rows and fp8 return (``BITWISE_CASES``) and requires the two outputs to be bitwise equal on every rank.
"""

from __future__ import annotations

import argparse
import itertools
import os
import queue
import socket
import time
import traceback
import zlib
from datetime import timedelta
from multiprocessing import TimeoutError as PoolTimeout
from multiprocessing import freeze_support, get_context

import pandas as pd
import torch
import torch.distributed as dist

import aiter
from aiter import test_common

SUPPORTED_GFX = ("gfx950",)
H, INTER, TOPK = 8192, 4096, 8
EPS = 1e-12
CHECKED = 8  # tokens per rank compared with the reference from each of the head, the tail and a random draw
RANK_TIMEOUT_S = (
    1800  # a world's whole run; a hung rank fails the test instead of the CI step
)
TRAP_SPIN_S = 5.0  # --trap-check: the op's spin limit
TRAP_WAIT_S = 600  # --trap-check: compile + the trapped call, at most
STRESS_REPLAYS = 5000  # --stress: graph replays per case
STRESS_CASE_BASE_S = (
    300  # --stress: a case's allowance for its eager references and captures ...
)
STRESS_CASE_PER_REPLAY_S = (
    0.02  # ... plus this per replay (a replay takes well under 2 ms); longer is a hang
)
STRESS_SETUP_TIMEOUT_S = 1200  # --stress: process start, weights and warm_up
GRAPH_ITERS = 20
_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


# ---------------------------------------------------------------------------------------------------------------------
# torch reference: activations MXFP8 (e4m3 [M, 8192] + e8m0 [M, 256]); weights MXFP4 per rank in row-major checkpoint
# layouts w1 [epr, 4096, 4096] (gate-only), w1_scale [epr, 4096, 256], w2 [epr, 8192, 2048], w2_scale [epr, 8192, 128];
# per route of expert e: g = x @ w1[e].T (fp32); act = relu(g)^2, quantized to MXFP8 per 32 columns; y = bf16(q @
# w2[e].T); slot = bf16(y * rsqrt(mean(y^2) + eps) * norm_scale[e]); out = bf16(sum over the 8 slots in slot order of
# w_route * slot, fp32).
# ---------------------------------------------------------------------------------------------------------------------
def dequant_mxfp4(codes, scales):
    lut = torch.cat([_GRID, -_GRID]).to(codes.device)
    v = torch.stack([lut[(codes & 0xF).long()], lut[(codes >> 4).long()]], dim=-1)
    return v.flatten(-2) * torch.exp2(scales.float() - 127.0).repeat_interleave(
        32, dim=-1
    )


def dequant_mxfp8(codes, scales):
    m, k = codes.shape
    v = codes.float().reshape(m, k // 32, 32)
    return (v * torch.exp2(scales.float() - 127.0).unsqueeze(-1)).reshape(m, k)


def quantize_mxfp8(x):
    m, k = x.shape
    blocks = x.float().reshape(m, k // 32, 32)
    u = (blocks.abs().amax(-1) * (1.0 / 448.0)).view(torch.int32)
    e = (u >> 23) & 255
    e = torch.where(((u & 0x7FFFFF) != 0) & (e < 255), e + 1, e).clamp_min(1)
    codes = (blocks * torch.exp2(127.0 - e.float()).unsqueeze(-1)).clamp(-448.0, 448.0)
    return codes.reshape(m, k).to(torch.float8_e4m3fn), e.to(torch.uint8)


def run_torch(
    x_codes,
    x_scales,
    weights,
    topk_weights,
    topk_ids,
    norm_scale,
    eps,
    fp8_return=False,
):
    """bf16 [M, 8192] of a source rank's tokens; ``weights``: one (w1, w1_scale, w2, w2_scale) per rank."""
    m = x_codes.shape[0]
    epr = weights[0][0].shape[0]
    ne = epr * len(weights)
    x = dequant_mxfp8(x_codes, x_scales)
    normed = torch.zeros((m, TOPK, H), dtype=torch.bfloat16, device=x.device)
    for e in topk_ids.unique().tolist():
        if not 0 <= e < ne:
            continue
        w1, w1s, w2, w2s = weights[e // epr]
        le = e % epr
        t, s = torch.nonzero(topk_ids == e, as_tuple=True)
        g = x[t] @ dequant_mxfp4(w1[le], w1s[le]).t()
        q = dequant_mxfp8(*quantize_mxfp8(torch.relu(g).square()))
        y = (q @ dequant_mxfp4(w2[le], w2s[le]).t()).bfloat16().float()
        if fp8_return:
            y = dequant_mxfp8(*quantize_mxfp8(y))
        rstd = torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)
        normed[t, s] = (y * rstd * norm_scale[e].float()).bfloat16()
    routed = ((topk_ids >= 0) & (topk_ids < ne)).float()
    w = topk_weights.float() * routed
    acc = normed[:, 0].float() * w[:, 0].unsqueeze(1)
    for s in range(1, TOPK):
        acc = acc + normed[:, s].float() * w[:, s].unsqueeze(1)
    return acc.bfloat16()


# ---------------------------------------------------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------------------------------------------------
def make_experts(seed, device, epr):
    """One rank's random MXFP4 experts, row-major uint8; output magnitudes differ by up to 16x over the experts (the
    per-expert norm is what makes them comparable)."""
    g = torch.Generator(device=device).manual_seed(seed)

    def rnd(lo, hi, shape):
        return torch.randint(
            lo, hi, shape, dtype=torch.uint8, device=device, generator=g
        )

    spread = (torch.arange(epr, device=device, dtype=torch.uint8) % 5).view(epr, 1, 1)
    return (
        rnd(0, 256, (epr, INTER, H // 2)),
        rnd(115, 121, (epr, INTER, H // 32)),
        rnd(0, 256, (epr, H, INTER // 2)),
        rnd(113, 119, (epr, H, INTER // 32)) + spread,
    )


def make_norm_scale(n_experts, device):
    g = torch.Generator(device=device).manual_seed(4242)
    return torch.rand((n_experts, H), device=device, generator=g) * 2 + 0.1


def make_routes(n, world, kind, seed, device, epr):
    """8 distinct global expert ids per token and route weights. uniform: equal odds; skew: odds ~ 1 / (rank + 1)
    over a fixed random order; hot: every route on rank 0's experts."""
    g = torch.Generator(device=device).manual_seed(seed)
    ne = epr * world
    logits = torch.zeros(ne, device=device)
    if kind == "skew":
        order = torch.randperm(
            ne, device=device, generator=torch.Generator(device=device).manual_seed(99)
        )
        logits[order] = -torch.log(torch.arange(1, ne + 1, device=device).float())
    elif kind == "hot":
        logits[epr:] = -1e4
    u = torch.rand((n, ne), device=device, generator=g).clamp_min(1e-20)
    ids = (logits - torch.log(-torch.log(u))).topk(TOPK, dim=1).indices.int()
    return ids, torch.rand((n, TOPK), device=device, generator=g) * 2


def make_tokens(n, seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((n, H), device=device, generator=g).bfloat16()
    codes, scales = quantize_mxfp8(x)
    return x, codes, scales


# (routing, tokens per rank for 8 ranks, bf16 rows, ids not routed: two slots of a token and all 8 of another);
# 2 / 4 ranks take the first counts
CASES = [
    ("uniform", [16] * 8, True, False),
    ("uniform", [64] * 8, False, True),
    ("skew", [192] * 8, True, False),
    ("hot", [0, 5, 300, 64, 1, 0, 128, 33], True, False),
    ("uniform", [1024] * 8, True, False),
    ("skew", [1024] * 8, True, False),
    ("hot", [1024] * 8, True, False),
    # the 1024-row tier (GEMM2 512 columns) and the 64-row tier (256 columns) push into one inbox; one rank idle
    ("uniform", [1024, 1000, 0, 512, 1024, 64, 1024, 900], True, False),
]
FULL_CASES = [  # (experts per rank, fp8 return, cases)
    (
        33,
        False,
        [
            ("skew", [16] * 8, True, False),
            ("uniform", [48, 0, 17, 130, 1, 64, 300, 5], True, True),
        ],
    ),
    (
        32,
        True,
        [
            ("uniform", [64] * 8, True, True),
            ("skew", [192] * 8, False, False),
            ("uniform", [1024] * 8, True, False),
        ],
    ),
]
REF_HOST = "amd_kernels.moe.fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8.host"
# (routing, tokens per rank for 8 ranks, rows_hint, bf16 rows, fp8 return): every token-count tier (1 token -> the
# 2-token tier, 2-4 -> 8, 5-8 -> 48, 9-48 -> 160, 161-192 through rows_hint, 49-1024 -> 1024), skewed routing, MXFP8
# rows, fp8 return, and every tier into one inbox with one rank idle
BITWISE_CASES = [
    ("uniform", [t] * 8, None, True, False)
    for t in (1, 2, 4, 8, 16, 48, 49, 128, 256, 512, 1024)
] + [
    ("uniform", [16] * 8, 180, True, False),
    ("skew", [1024] * 8, None, True, False),
    ("hot", [1024] * 8, None, True, False),
    ("hot", [16] * 8, None, True, False),
    ("uniform", [8] * 8, None, False, False),
    ("uniform", [1024] * 8, None, False, False),
    ("skew", [1, 4, 8, 48, 49, 512, 1024, 0], None, True, False),
    ("uniform", [16] * 8, None, True, True),
    ("uniform", [1024] * 8, None, True, True),
]


# (routing, tokens per rank): every token tier, skew, one rank idle
FALLBACK_CASES = [
    ("uniform", [1] * 8),
    ("uniform", [8] * 8),
    ("uniform", [16] * 8),
    ("skew", [128] * 8),
    ("hot", [1024] * 8),
    ("uniform", [1024, 1000, 0, 512, 1024, 64, 1024, 900]),
]

# --stress: (routing, tokens per rank); small calls first (a short call makes a starved workgroup likely)
STRESS_CASES = [
    ("uniform", [1] * 8),
    ("uniform", [8] * 8),
    ("skew", [8] * 8),
    ("uniform", [48] * 8),
    ("skew", [192] * 8),
    ("hot", [1024] * 8),
    ("uniform", [1024, 1000, 0, 512, 1024, 64, 1024, 900]),
]


class _Rank:
    rank = world = device = group = op = weights = raws = norm_scale = errors = None


R = _Rank()


def _cos(a, b):
    cos = torch.nn.functional.cosine_similarity(
        a.double().flatten(), b.double().flatten(), dim=0
    ).item()
    row = (
        torch.nn.functional.cosine_similarity(a.double(), b.double(), dim=1)
        .min()
        .item()
    )
    return cos, row


def _max_over_ranks(v: float) -> float:
    t = torch.tensor([v], dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=R.group)
    return float(t.item())


def _all_ok(ok: bool) -> bool:
    t = torch.tensor([int(ok)])
    dist.all_reduce(t, op=dist.ReduceOp.MIN, group=R.group)
    return bool(t.item())


@test_common.benchmark()
def fused_ep_case(world, epr, routing, tokens, rows, fp8_return, case):
    rank, dev, op = R.rank, R.device, R.op
    kind, counts, bf16, bad_ids = case
    m = counts[rank]
    seed = zlib.crc32(repr(case).encode()) % 1000  # the same on every rank and run
    ids, tw = make_routes(max(m, 1), world, kind, 31 * seed + rank, dev, epr)
    ids, tw = ids[:m], tw[:m]
    if bad_ids and m > 3:
        ids[1, 2] = -1
        ids[2, 0] = epr * world + 5
        ids[3] = -1  # a token no expert serves: its output row is zero
    x, codes, scales = make_tokens(max(m, 1), 77 * seed + rank, dev)
    x, codes, scales = x[:m], codes[:m], scales[:m]
    args = (x, None) if bf16 else (codes, scales)
    ns = R.norm_scale
    errs = []
    out = op(*args, R.weights, tw, ids, ns, EPS, fp8_return=fp8_return)
    torch.cuda.synchronize()
    again = op(*args, R.weights, tw, ids, ns, EPS, fp8_return=fp8_return)
    torch.cuda.synchronize()
    if not torch.equal(out, again):
        errs.append("two runs differ")
    # other tokens on the same routes (the same arena rows and slots), then the first tokens again
    x2, c2, s2 = make_tokens(max(m, 1), 1000 + 77 * seed + rank, dev)
    op(
        *((x2[:m], None) if bf16 else (c2[:m], s2[:m])),
        R.weights,
        tw,
        ids,
        ns,
        EPS,
        fp8_return=fp8_return,
    )
    third = op(*args, R.weights, tw, ids, ns, EPS, fp8_return=fp8_return)
    torch.cuda.synchronize()
    if not torch.equal(out, third):
        errs.append("the run after other tokens on the same routes differs")
    cos, row = 1.0, 1.0
    if m:
        # a token's row depends on no other token: check the first and last rows and a seeded random draw
        g = torch.Generator(device="cpu").manual_seed(seed + rank)
        head = torch.arange(min(m, CHECKED))
        tail = torch.arange(max(m - CHECKED, 0), m)
        draw = torch.randperm(m, generator=g)[:CHECKED]
        sel = torch.unique(torch.cat([head, tail, draw])).to(dev)
        q, s = quantize_mxfp8(x[sel]) if bf16 else (codes[sel], scales[sel])
        want = run_torch(
            q, s, R.raws, tw[sel], ids[sel], ns, EPS, fp8_return=fp8_return
        )
        got = out[sel]
        live = want.double().norm(dim=1) > 0
        if (got[~live] != 0).any():
            errs.append("unrouted tokens not zero")
        if bad_ids and m > 3 and live.all():
            errs.append("the unrouted token was not checked")
        if live.any():
            cos, row = _cos(got[live], want[live])
        if not (cos >= 0.99999 and row >= 0.9999):
            errs.append(f"cosine {cos:.7f}, worst row {row:.6f}")
        if torch.isnan(out.float()).any():
            errs.append("NaN")
    # CUDA graph: a replay on new inputs equals the eager run on them, bit for bit; its replay time is the row's time
    sx, sc, ss = (t.clone() for t in (x, codes, scales))
    sids, stw = ids.clone(), tw.clone()
    gout = torch.empty((max(m, 1), H), dtype=torch.bfloat16, device=dev)
    gargs = (sx, None) if bf16 else (sc, ss)
    graph = torch.cuda.CUDAGraph()
    dist.barrier(group=R.group)
    with torch.cuda.graph(graph):
        op(*gargs, R.weights, stw, sids, ns, EPS, out=gout, fp8_return=fp8_return)
    nx, nc, nsc = make_tokens(max(m, 1), 5 + rank, dev)
    nids, ntw = make_routes(max(m, 1), world, kind, 9 + rank, dev, epr)
    sx.copy_(nx[:m])
    sc.copy_(nc[:m])
    ss.copy_(nsc[:m])
    sids.copy_(nids[:m])
    stw.copy_(ntw[:m])
    dist.barrier(group=R.group)
    graph.replay()
    torch.cuda.synchronize()
    eager = op(*gargs, R.weights, stw, sids, ns, EPS, fp8_return=fp8_return)
    torch.cuda.synchronize()
    if not torch.equal(gout[:m], eager):
        errs.append("graph replay differs from eager")
    dist.barrier(group=R.group)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
        enable_timing=True
    )
    graph.replay()
    start.record()
    for _ in range(GRAPH_ITERS):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    us = _max_over_ranks(start.elapsed_time(end) * 1e3 / GRAPH_ITERS)
    del graph
    routes = sum(min(c, 1024) for c in counts[:world]) * TOPK
    flops = 2.0 * routes * (H * INTER + INTER * H)  # over all ranks
    ok = _all_ok(not errs)
    if errs:
        R.errors.extend(f"rank {rank} {routing} {counts[:world]}: {e}" for e in errs)
    return {
        "fused_ep us": us,
        "fused_ep TFLOPS": flops / world / us / 1e6,
        "cos": cos,
        "worst row cos": row,
        "status": "PASS" if ok else "FAIL",
    }


def check_rejections(op, w, ns, epr, world, dev):
    """Inputs the kernel cannot read safely raise ValueError on the host before any launch (every rank alike)."""
    m = 4
    x, codes, scales = make_tokens(m, 3, dev)
    ids, tw = make_routes(m, world, "uniform", 3, dev, epr)
    W = type(w)
    bad = {
        "x width": ((x[:, :4096].contiguous(), None, w, tw, ids, ns), {}),
        "x dtype": ((x.float(), None, w, tw, ids, ns), {}),
        "x not contiguous": ((x.t().contiguous().t(), None, w, tw, ids, ns), {}),
        "x on cpu": ((x.cpu(), None, w, tw, ids, ns), {}),
        "mxfp8 without scales": ((codes, None, w, tw, ids, ns), {}),
        "scales shape": ((codes, scales[:, :128].contiguous(), w, tw, ids, ns), {}),
        "bf16 with scales": ((x, scales, w, tw, ids, ns), {}),
        "topk_ids rows": ((x, None, w, tw, ids[:2], ns), {}),
        "topk_weights cols": ((x, None, w, tw[:, :4].contiguous(), ids, ns), {}),
        "norm_scale shape": ((x, None, w, tw, ids, ns[:-1]), {}),
        "weights experts": (
            (
                x,
                None,
                W(w.w1[: w.w1.shape[0] // 2], w.w1_scale, w.w2, w.w2_scale),
                tw,
                ids,
                ns,
            ),
            {},
        ),
        "weights w1 / w2 swapped": (
            (x, None, W(w.w2, w.w2_scale, w.w1, w.w1_scale), tw, ids, ns),
            {},
        ),
        "x not 2-D": ((x.view(-1), None, w, tw, ids, ns), {}),
        "scales dtype": ((codes, scales.int(), w, tw, ids, ns), {}),
        "topk_ids int64": ((x, None, w, tw, ids.long(), ns), {}),
        "norm_scale dtype": ((x, None, w, tw, ids, ns.bfloat16()), {}),
        "weights on cpu": (
            (x, None, W(w.w1.cpu(), w.w1_scale, w.w2, w.w2_scale), tw, ids, ns),
            {},
        ),
        "out shape": (
            (x, None, w, tw, ids, ns),
            {"out": torch.empty((m + 1, H), dtype=torch.bfloat16, device=dev)},
        ),
        "out dtype": (
            (x, None, w, tw, ids, ns),
            {"out": torch.empty((m, H), device=dev)},
        ),
        "too many tokens": (
            (
                torch.empty((1025, H), dtype=torch.bfloat16, device=dev),
                None,
                w,
                tw,
                ids,
                ns,
            ),
            {},
        ),
        "eps 0": ((x, None, w, tw, ids, ns), {"eps": 0.0}),
        "eps nan": ((x, None, w, tw, ids, ns), {"eps": float("nan")}),
        "rows_hint negative": ((x, None, w, tw, ids, ns), {"rows_hint": -1}),
        "rows_hint too large": ((x, None, w, tw, ids, ns), {"rows_hint": 1025}),
        "topk_ids None": ((x, None, w, tw, None, ns), {}),
        "topk_weights int": ((x, None, w, tw.int(), ids, ns), {}),
        "topk_ids on cpu": ((x, None, w, tw, ids.cpu(), ns), {}),
        "norm_scale on cpu": ((x, None, w, tw, ids, ns.cpu()), {}),
        "weights scales swapped": (
            (x, None, W(w.w1, w.w2_scale, w.w2, w.w1_scale), tw, ids, ns),
            {},
        ),
        "out not contiguous": (
            (x, None, w, tw, ids, ns),
            {
                "out": torch.empty((H, m), dtype=torch.bfloat16, device=dev).t(),
            },
        ),
        "eps 0 in fp32": ((x, None, w, tw, ids, ns), {"eps": 1e-50}),
        "eps beyond fp32": ((x, None, w, tw, ids, ns), {"eps": 1e40}),
        "fp8_return not bool": ((x, None, w, tw, ids, ns), {"fp8_return": 1}),
    }
    missed = []
    for name, (args, kw) in bad.items():
        kw = {"eps": EPS, **kw}
        try:
            op(*args, **kw)
            missed.append(name)
        except ValueError:
            pass
    # one rank's bad input: that rank raises after taking its part as an idle rank; its peers return their usual
    # output (a token's row does not depend on the other ranks' tokens), and the next calls are unaffected
    first = op(x, None, w, tw, ids, ns, EPS).clone()
    culprit = world - 1
    xb = x.float() if R.rank == culprit else x
    try:
        lone = op(xb, None, w, tw, ids, ns, EPS)
        torch.cuda.synchronize()
        if R.rank == culprit:
            missed.append(f"x dtype on rank {culprit} only")
        elif not torch.equal(lone, first):
            missed.append(f"a peer's output while rank {culprit} rejected its input")
    except ValueError:
        if R.rank != culprit:
            missed.append(f"a peer raised while only rank {culprit} rejected its input")
    again = op(x, None, w, tw, ids, ns, EPS)
    torch.cuda.synchronize()
    if not torch.equal(first, again):
        missed.append("a call after one rank's rejection differs from the first")
    # idle rank: out with no rows is accepted
    empty = op(
        x[:0],
        None,
        w,
        tw[:0],
        ids[:0],
        ns,
        EPS,
        out=torch.empty((0, H), dtype=torch.bfloat16, device=dev),
    )
    if empty.shape != (0, H):
        missed.append(f"m = 0 returned {tuple(empty.shape)}")
    torch.cuda.synchronize()
    return missed


def bitwise_vs_ref(ref_name, world, epr):
    """The source package's op (``ref_name``: its host module) on the same inputs and weights as this op, at every
    case of ``BITWISE_CASES``: the outputs must be bitwise equal on every rank. Returns the summary rows.
    """
    import importlib

    from aiter.ops.flydsl import fused_ep_moe_relu2_norm as port

    ref_host = importlib.import_module(ref_name)
    rank, dev, op, w, ns = R.rank, R.device, R.op, R.weights, R.norm_scale
    if tuple(ref_host.DISPATCH) != tuple(port.DISPATCH):
        raise AssertionError(f"{ref_name}.DISPATCH differs from the port's token tiers")
    ref = ref_host.ExpertParallel(rank, world, R.group, dev, epr=epr)
    rw = ref_host.ExpertWeights.from_shuffled(w.w1, w.w1_scale, w.w2, w.w2_scale)
    for fp8 in (False, True):
        op.warm_up(w, fp8_return=fp8)
        ref.warm_up(rw, fp8_return=fp8)
    rows = []
    for case in BITWISE_CASES:
        kind, counts, hint, bf16, fp8 = case
        m = counts[rank]
        seed = zlib.crc32(repr(case).encode()) % 1000
        bad_tokens = 0
        for k in range(2):  # two input sets per case
            ids, tw = make_routes(
                max(m, 1), world, kind, 31 * seed + 7 * k + rank, dev, epr
            )
            x, codes, scales = make_tokens(max(m, 1), 77 * seed + 7 * k + rank, dev)
            args = (x[:m], None) if bf16 else (codes[:m], scales[:m])
            ids, tw = ids[:m], tw[:m]
            got = op(*args, w, tw, ids, ns, EPS, rows_hint=hint, fp8_return=fp8)
            want = ref(*args, rw, tw, ids, ns, EPS, rows_hint=hint, fp8_return=fp8)
            torch.cuda.synchronize()
            bad_tokens += int(
                (got.view(torch.int16) != want.view(torch.int16)).any(1).sum()
            )
        bad = int(_max_over_ranks(bad_tokens))
        if bad_tokens:
            R.errors.append(
                f"rank {rank} bitwise vs {ref_name} {kind} {counts} hint {hint} fp8_return {fp8}: "
                f"{bad_tokens} tokens differ"
            )
        rows.append(
            {
                "world": world,
                "epr": epr,
                "routing": f"bitwise vs amd-kernels: {kind}{'' if bf16 else ' mxfp8'}",
                "tokens": max(counts),
                "rows": ",".join(map(str, counts)) + (f" hint {hint}" if hint else ""),
                "fp8_return": fp8,
                "tokens differing (max over ranks)": bad,
                "status": "PASS" if not bad else "FAIL",
            }
        )
    return rows


def check_fallback(world, epr):
    """A second op whose waits give up after one poll (every fallback path runs) vs the default op, bitwise, eager and
    graph replay, at every case of ``FALLBACK_CASES``. Returns the summary rows."""
    from aiter.ops.flydsl.fused_ep_moe_relu2_norm import FusedEpMoeRelu2Norm

    rank, dev, op, w, ns = R.rank, R.device, R.op, R.weights, R.norm_scale
    rows = []
    try:  # every rank passes 0: every rank raises, before any allocation
        FusedEpMoeRelu2Norm(rank, world, R.group, dev, epr=epr, help_polls=0)
        bad_hp = True
    except ValueError:
        bad_hp = False
    if bad_hp:
        R.errors.append(f"rank {rank}: help_polls=0 accepted")
    rows.append(
        {
            "world": world,
            "epr": epr,
            "routing": "help_polls 0 rejected",
            "status": "FAIL" if bad_hp else "PASS",
        }
    )
    fb = FusedEpMoeRelu2Norm(rank, world, R.group, dev, epr=epr, help_polls=1)
    fb.warm_up(w)
    try:
        for case in FALLBACK_CASES:
            kind, counts = case
            m = counts[rank]
            seed = zlib.crc32(repr(case).encode()) % 1000
            ids, tw = make_routes(max(m, 1), world, kind, 13 * seed + rank, dev, epr)
            x, _, _ = make_tokens(max(m, 1), 17 * seed + rank, dev)
            x, ids, tw = x[:m], ids[:m], tw[:m]
            want = op(x, None, w, tw, ids, ns, EPS)
            got = fb(x, None, w, tw, ids, ns, EPS)
            out = torch.empty_like(want)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fb(x, None, w, tw, ids, ns, EPS, out=out)
            bad_g = 0
            for _ in range(3):
                out.zero_()
                g.replay()
                torch.cuda.synchronize()
                bad_g += int(
                    (out.view(torch.int16) != want.view(torch.int16)).any(1).sum()
                )
            bad_e = int((got.view(torch.int16) != want.view(torch.int16)).any(1).sum())
            bad = int(_max_over_ranks(bad_e + bad_g))
            if bad_e + bad_g:
                R.errors.append(
                    f"rank {rank} fallback op vs default {kind} {counts}: {bad_e} tokens differ eager, "
                    f"{bad_g} over 3 graph replays"
                )
            rows.append(
                {
                    "world": world,
                    "epr": epr,
                    "routing": f"fallbacks always on vs default: {kind}",
                    "tokens": max(counts),
                    "rows": ",".join(map(str, counts)),
                    "tokens differing (max over ranks)": bad,
                    "status": "PASS" if not bad else "FAIL",
                }
            )
    finally:
        torch.cuda.synchronize()
        fb.close()
    return rows


def stress_case_timeout(replays):
    """--stress: seconds a case may take before it counts as a hang."""
    return STRESS_CASE_BASE_S + STRESS_CASE_PER_REPLAY_S * replays


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _run_rank(rank, world, port, runs, bitwise_ref=None):
    from flydsl.compiler.jit_function import MlirCompiler

    from aiter.ops.flydsl.fused_ep_moe_relu2_norm import (
        FusedEpMoeRelu2Norm,
        FusedEpMoeWeights,
    )

    torch.set_num_threads(8)
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world,
        timeout=timedelta(minutes=10),
    )
    R.rank, R.world, R.device, R.group, R.errors = (
        rank,
        world,
        dev,
        dist.group.WORLD,
        [],
    )
    if rank:
        aiter.logger.setLevel("WARNING")
    rows = []
    op = None
    try:
        for epr, fp8, cases in runs:
            R.raws = [make_experts(100 + r, dev, epr) for r in range(world)]
            R.weights = FusedEpMoeWeights.from_row_major(*R.raws[rank])
            R.norm_scale = make_norm_scale(epr * world, dev)
            if op is None or op.epr != epr:
                if op is not None:
                    op.close()
                op = R.op = FusedEpMoeRelu2Norm(rank, world, R.group, dev, epr=epr)
            op.warm_up(R.weights, fp8_return=fp8)
            missed = check_rejections(op, R.weights, R.norm_scale, epr, world, dev)
            if missed:
                R.errors.append(
                    f"rank {rank}: accepted bad inputs: {', '.join(missed)}"
                )
            rows.append(
                {
                    "world": world,
                    "epr": epr,
                    "routing": "rejected inputs",
                    "status": "FAIL" if missed else "PASS",
                }
            )
            compile_ = MlirCompiler.compile

            def unexpected(*a, **kw):
                raise AssertionError("FlyDSL compile after warm_up")

            MlirCompiler.compile = unexpected
            try:
                for case in cases:
                    kind, counts, bf16, _ = case
                    routing = f"{kind}{'' if bf16 else ' mxfp8'}"
                    row = fused_ep_case(
                        world,
                        epr,
                        routing,
                        max(counts[:world]),
                        ",".join(map(str, counts[:world])),
                        fp8,
                        case,
                    )
                    rows.append(row)
            finally:
                MlirCompiler.compile = compile_
            if world == 8 and epr == 32 and not fp8:
                rows += check_fallback(world, epr)
            if bitwise_ref and epr == 32 and not fp8:
                rows += bitwise_vs_ref(bitwise_ref, world, epr)
        op.close()
        x1, _, _ = make_tokens(1, 1, dev)
        ids1, tw1 = make_routes(1, world, "uniform", 1, dev, op.epr)
        try:
            op(x1, None, R.weights, tw1, ids1, R.norm_scale, EPS)
            closed_ok = False
        except ValueError:
            closed_ok = True
        if not closed_ok:
            R.errors.append(f"rank {rank}: a call after close() was accepted")
        rows.append(
            {
                "world": world,
                "routing": "call after close() rejected",
                "status": "PASS" if closed_ok else "FAIL",
            }
        )
    except Exception:  # noqa: BLE001
        R.errors.append(f"rank {rank}: {traceback.format_exc()[-4000:]}")
        rows.append({"world": world, "status": "FAIL (exception)"})
    finally:
        dist.destroy_process_group()
    return rows, R.errors


def _trap_rank(rank, port, q):
    """--trap-check, one of 2 ranks: rank 0 calls alone (rank 1 builds the op, then sleeps)."""
    from aiter.ops.flydsl.fused_ep_moe_relu2_norm import (
        FusedEpMoeRelu2Norm,
        FusedEpMoeWeights,
    )

    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timedelta(minutes=10),
    )
    try:
        op = FusedEpMoeRelu2Norm(
            rank, 2, dist.group.WORLD, dev, spin_timeout_s=TRAP_SPIN_S
        )
        w = FusedEpMoeWeights.from_row_major(*make_experts(100 + rank, dev, 32))
        ns = make_norm_scale(64, dev)
        x, _, _ = make_tokens(16, 7 + rank, dev)
        ids, tw = make_routes(16, 2, "uniform", 7 + rank, dev, 32)
        dist.barrier()
        if rank == 0:
            q.put(("launch", time.time()))
            op(x, None, w, tw, ids, ns, EPS)  # rank 1 never makes this call
            torch.cuda.synchronize()
            q.put(("returned", time.time()))
        else:
            time.sleep(TRAP_WAIT_S)
    except Exception:  # noqa: BLE001 - a raised HIP error is the trap too
        q.put(("error", time.time(), traceback.format_exc()[-2000:]))
    q.close()
    q.join_thread()
    os._exit(0)


def trap_check():
    """2 ranks: rank 0's lone launch must trap (its process dies, or raises a HIP error), not hang or return."""
    ctx = get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target=_trap_rank, args=(r, port, q)) for r in range(2)]
    for p in procs:
        p.start()
    t_end = time.time() + TRAP_WAIT_S
    events = {}
    while time.time() < t_end and procs[0].is_alive():
        procs[0].join(timeout=0.2)
    gone = time.time()
    hung = procs[0].is_alive()
    while not q.empty():
        ev = q.get()
        events[ev[0]] = ev
    for p in procs:
        if p.is_alive():
            p.kill()
        p.join()
    launch = events.get("launch")
    after = (
        (events["error"][1] if "error" in events else gone) - launch[1]
        if launch
        else None
    )
    # a trap: rank 0 died by a signal / non-zero exit (HSA exception abort) or raised a HIP error, after the limit
    trapped = procs[0].exitcode not in (0, None) or "error" in events
    ok = (
        launch is not None
        and "returned" not in events
        and not hung
        and trapped
        and after >= TRAP_SPIN_S * 0.9
    )
    detail = f"rank 0 exit code {procs[0].exitcode}; " + (
        events["error"][2].strip().splitlines()[-1] if "error" in events else ""
    )
    row = {
        "world": 2,
        "routing": f"trap check: rank 1 never calls (spin limit {TRAP_SPIN_S} s)",
        "lone launch failed after s (compile included)": (
            None if after is None else round(after, 1)
        ),
        "status": "PASS" if ok else "FAIL",
    }
    errors = [] if ok else [f"trap check: {events.keys()} {detail} after {after}"]
    return row, errors


def _stress_rank(rank, world, port, q, replays):
    """--stress, one of ``world`` ranks: per case of ``STRESS_CASES``, ``replays`` graph replays beside a competing
    GEMM, every output bitwise against the eager output of its set. Rank 0 reports progress on ``q``.
    """
    import random

    from aiter.ops.flydsl.fused_ep_moe_relu2_norm import (
        FusedEpMoeRelu2Norm,
        FusedEpMoeWeights,
    )

    try:
        torch.cuda.set_device(rank)
        dev = torch.device("cuda", rank)
        dist.init_process_group(
            "gloo",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=rank,
            world_size=world,
            timeout=timedelta(minutes=30),
        )
        R.rank, R.group = rank, dist.group.WORLD
        epr = 32
        op = FusedEpMoeRelu2Norm(rank, world, R.group, dev, epr=epr)
        w = FusedEpMoeWeights.from_row_major(*make_experts(100 + rank, dev, epr))
        ns = make_norm_scale(epr * world, dev)
        op.warm_up(w)
        side = torch.cuda.Stream(device=dev)
        ga = torch.randn(8192, 8192, device=dev, dtype=torch.bfloat16)
        gb = torch.randn(8192, 8192, device=dev, dtype=torch.bfloat16)
        gc = torch.empty_like(ga)
        for case in STRESS_CASES:
            kind, counts = case
            name = f"{kind} {counts}"
            if rank == 0:
                q.put(("case", name, time.time()))
            m = counts[rank]
            seed = zlib.crc32(repr(case).encode()) % 1000
            sets, refs, outs, graphs = [], [], [], []
            for k in range(4):
                ids, tw = make_routes(
                    max(m, 1), world, kind, 41 * seed + 7 * k + rank, dev, epr
                )
                x, _, _ = make_tokens(max(m, 1), 43 * seed + 7 * k + rank, dev)
                sets.append((x[:m], ids[:m], tw[:m]))
            for x, ids, tw in sets:
                refs.append(op(x, None, w, tw, ids, ns, EPS).clone())
            torch.cuda.synchronize()
            dist.barrier(group=R.group)
            for x, ids, tw in sets:
                out = torch.empty((max(m, 1), H), dtype=torch.bfloat16, device=dev)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    op(x, None, w, tw, ids, ns, EPS, out=out)
                outs.append(out)
                graphs.append(g)
            torch.cuda.synchronize()
            dist.barrier(group=R.group)
            bad = torch.zeros((), dtype=torch.int64, device=dev)
            rng = random.Random(1000003 * rank + seed)
            for i in range(replays):
                k = i % len(graphs)
                if (
                    rng.random() < 0.5
                ):  # a GEMM on this GPU holding CUs while the launch starts
                    side.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(side):
                        torch.mm(ga, gb, out=gc)
                torch.cuda._sleep(
                    rng.randrange(0, 200_000)
                )  # 0 to ~100 us of skew between the ranks
                graphs[k].replay()
                bad += (outs[k][:m] != refs[k]).any().to(torch.int64)
                if i % 250 == 249:
                    torch.cuda.synchronize()
                    side.synchronize()
            torch.cuda.synchronize()
            side.synchronize()
            t = torch.tensor([float(bad.item())], dtype=torch.float64)
            dist.all_reduce(t, op=dist.ReduceOp.SUM, group=R.group)
            if rank == 0:
                q.put(("done", name, int(t.item()), time.time()))
            del graphs
        op.close()
        if rank == 0:
            q.put(("end", time.time()))
    except Exception:  # noqa: BLE001
        q.put(("error", rank, traceback.format_exc()[-2000:]))
    q.close()
    q.join_thread()
    os._exit(0)


def stress_check(replays, world=8):
    """--stress: ``world`` ranks in their own processes; a case not done within ``stress_case_timeout(replays)`` is a
    hang (every process is killed); a rank that dies is reported as such. Returns the summary rows and errors.
    """
    ctx = get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    procs = [
        ctx.Process(target=_stress_rank, args=(r, world, port, q, replays))
        for r in range(world)
    ]
    for p in procs:
        p.start()
    rows, errors = [], []
    case, deadline, ended, dead = (
        "setup",
        time.time() + STRESS_SETUP_TIMEOUT_S,
        False,
        [],
    )
    case_t = time.time()
    while not ended and not errors:
        try:
            ev = q.get(timeout=1.0)
        except queue.Empty:
            # a rank that exits non-zero died; one that exits 0 finished (its last events are in the queue)
            dead = [r for r, p in enumerate(procs) if p.exitcode not in (None, 0)]
            if dead or time.time() > deadline or all(p.exitcode == 0 for p in procs):
                break
            continue
        if ev[0] == "case":
            case, case_t = ev[1], ev[2]
            deadline = case_t + stress_case_timeout(replays)
        elif ev[0] == "done":
            rows.append(
                {
                    "world": world,
                    "routing": f"stress: {ev[1]}",
                    "replays": replays,
                    "mismatches": ev[2],
                    "case s": round(ev[3] - case_t, 1),
                    "status": "PASS" if ev[2] == 0 else "FAIL",
                }
            )
            if ev[2]:
                errors.append(
                    f"stress {ev[1]}: {ev[2]} replays differ (summed over ranks)"
                )
        elif ev[0] == "end":
            ended = True
        elif ev[0] == "error":
            errors.append(f"stress rank {ev[1]}: {ev[2]}")
    while True:  # what the ranks reported before the loop stopped
        try:
            ev = q.get_nowait()
        except queue.Empty:
            break
        if ev[0] == "error":
            errors.append(f"stress rank {ev[1]}: {ev[2]}")
        ended = ended or ev[0] == "end"
    if not ended and not errors:
        if dead:
            codes = [procs[r].exitcode for r in dead]
            what = f"rank(s) {dead} exited (codes {codes}) in case {case}"
            status = "FAIL (rank died)"
        elif all(p.exitcode == 0 for p in procs):
            what = f"every rank exited in case {case} without finishing"
            status = "FAIL"
        else:
            limit = stress_case_timeout(replays)
            what = f"no progress in case {case} within {limit:.0f} s (a hang)"
            status = "FAIL (hang)"
        errors.append(f"stress: {what}")
        rows.append({"world": world, "routing": f"stress: {case}", "status": status})
    for p in procs:
        if ended:
            p.join(timeout=60)
        if p.is_alive():
            p.kill()
        p.join(timeout=30)
    return rows, errors


def _runs(full):
    runs = [(32, False, CASES)]
    return runs + FULL_CASES if full else runs


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter, description=__doc__
    )
    test_common.add_multigpu_args(
        parser, tp_choices=(2, 4, 8), dtypes=None, tp_flags=("-w", "--world-sizes")
    )
    parser.add_argument(
        "--trap-check",
        action="store_true",
        help="2 ranks, spin limit 5 s: a launch whose peer never calls must trap, not hang",
    )
    parser.add_argument(
        "--bitwise-ref",
        nargs="?",
        const=REF_HOST,
        default=None,
        metavar="MODULE",
        help="8 ranks: also require bitwise-equal output to the source package's op (host module, default %(const)s)",
    )
    parser.add_argument(
        "--stress",
        nargs="?",
        type=int,
        const=STRESS_REPLAYS,
        default=None,
        metavar="REPLAYS",
        help="8 ranks: graph replays beside a competing GEMM on another stream, bitwise; a hang fails "
        "(default %(const)s replays per case)",
    )
    args = parser.parse_args()
    if args.stress is not None and args.stress < 1:
        parser.error("--stress takes a positive number of replays")
    if not torch.cuda.is_available():
        aiter.logger.warning("fused EP MoE needs gfx950 GPUs; skipping")
        return 0
    from aiter.ops.flydsl.fused_ep_moe_relu2_norm import (
        fused_ep_moe_relu2_norm_supported,
    )

    if not fused_ep_moe_relu2_norm_supported():
        aiter.logger.warning("fused EP MoE needs gfx950 GPUs; skipping")
        return 0
    tps, _ = test_common.resolve_multigpu_args(args)
    rows, errors = [], []
    for world in tps:
        if torch.cuda.device_count() < world:
            aiter.logger.warning("needs %d GPUs; skipping world %d", world, world)
            continue
        runs = _runs(args.full) if world == 8 else [(32, False, [CASES[0], CASES[3]])]
        port = _free_port()
        pool = get_context("spawn").Pool(processes=world)
        job = pool.starmap_async(
            _run_rank,
            [
                (r, world, port, runs, args.bitwise_ref if world == 8 else None)
                for r in range(world)
            ],
        )
        try:
            results = job.get(timeout=RANK_TIMEOUT_S)
        except PoolTimeout:
            pool.terminate()
            errors.append(f"world {world}: ranks did not finish in {RANK_TIMEOUT_S} s")
            continue
        except Exception as exc:  # noqa: BLE001 - a rank died outside its own handler
            pool.terminate()
            errors.append(f"world {world}: {type(exc).__name__}: {exc}")
            continue
        finally:
            pool.close()
            pool.join()
        rows += results[0][0]
        errors += list(itertools.chain.from_iterable(e for _, e in results))
    if args.trap_check and torch.cuda.device_count() >= 2:
        row, errs = trap_check()
        rows.append(row)
        errors += errs
    if args.stress is not None:
        if torch.cuda.device_count() >= 8:
            st_rows, errs = stress_check(args.stress)
            rows += st_rows
            errors += errs
        else:
            aiter.logger.warning("--stress needs 8 GPUs; skipping")
    if rows:
        df = pd.DataFrame(rows)
        aiter.logger.info(
            "fused EP MoE relu2 norm summary (markdown):\n%s",
            df.to_markdown(index=False),
        )
    for e in errors:
        aiter.logger.error("FAIL %s", e)
    failed = errors or any(
        not str(r.get("status", "")).startswith("PASS") for r in rows
    )
    print(f"completed rows={len(rows)} failures={len(errors)}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    freeze_support()
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    raise SystemExit(main())
