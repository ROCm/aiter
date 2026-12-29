# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""MegaMoEGfx942 accuracy and performance on 8 (``--world 4``: 4) GPUs, every output
against an fp32 reference. After the calls the layer refuses, an instance per x quant
(per 1x128 and per token) runs main, the hybrid path (also on x quantized beforehand)
and small_M, eagerly and as a CUDA graph, on ranks with different token counts (one
with none), padding rows, invalid slots and a NaN row, then the hybrid path's split of
experts' rows into large_M and main tasks; a layer at full capacity closes the run. The
default is CI's run, kept short: a kernel compiles on its first call, so the cases share
their kernels and only full capacity adds its own (the wide and cached-W variants).
``--world``, ``--model``, ``--redundant`` and ``--quant`` take lists (one spawn per
configuration), the other options add cases. ``--quant a8w8_ptpc``: FP8 experts with
per-output-channel scales (vLLM's PTPC FP8), some channels of scale 0 over non-zero
bytes. ``--norm``: the layers with the post-GEMM2 RMSNorm (Muse Spark's post-expert
norm: sum_k w_k * rms_norm((1 + g) * y_k), g a bf16 weight of 0.1 x randn). Neither has
small_M. Without arguments (CI's run) a short Muse Spark a8w8_ptpc + norm configuration
follows on 8 ranks (MUSE_CI_CASE: refusals, one extend batch eagerly, x per 1x128, the
hybrid path's split; no full capacity).

    python3 op_tests/multigpu_tests/test_mega_moe_gfx942.py
    HIP_VISIBLE_DEVICES=2,3,4,5 python3 op_tests/multigpu_tests/test_mega_moe_gfx942.py \\
        --world 4 --model DeepSeek-V4.1-Flash MiMo-V2.6-Flash
    python3 op_tests/multigpu_tests/test_mega_moe_gfx942.py --model Muse-Spark \\
        --quant a8w8_ptpc --norm
"""

import argparse
import gc
import itertools
import logging
import os
import socket
import sys
import threading
import time
import traceback
import weakref

# max_tok_per_rank 16384: up to 4.3 GiB of the heap a layer (top-8), and -m builds the
# next full-capacity layer before the last one goes.
os.environ.setdefault("MORI_SHMEM_HEAP_SIZE", "16G")

import pandas as pd
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight, shuffle_weight_a16w4
from aiter.test_common import benchmark, checkAllclose, run_perftest
from aiter.utility import fp4_utils

WORLD = 8
# Rows per rank of the default cases, a decode and an extend batch, by world size: the
# ranks hold different counts, one holds none. Every rank stays below
# ExtendRuntime.big_tokens (DeepSeek-V4-Flash: 512 at EP8, 1024 at EP4), from which the
# main path (on MI300X the hybrid path too) runs its cached-W variant, one more kernel
# to compile: the full-capacity case runs those.
WORLD_TOKENS = {
    8: [(37, 1, 128, 5, 0, 100, 7, 77), (300, 1, 37, 500, 0, 128, 450, 64)],
    4: [(37, 1, 128, 0), (300, 999, 0, 700)],
}
# Each model's MoE layer: H, I, experts, top-k, activation, swiglu_limit (0: no clamp).
MODELS = {
    "DeepSeek-V4-Flash": (4096, 2048, 256, 6, "silu", 10.0),
    "DeepSeek-V4.1-Flash": (5120, 2304, 384, 6, "silu", 10.0),
    "MiMo-V2.6-Flash": (4096, 2048, 256, 8, "silu", 0.0),
    "Muse-Spark": (4096, 4096, 256, 8, "silu", 0.0),
}
H, I, E, TOPK, ACT, SWIGLU_LIMIT = MODELS["DeepSeek-V4-Flash"]
E_LOCAL = E // WORLD
# Not a power of two: max_tok_per_rank is a hard limit below the capacity (1024).
MTPR, SMALL_MTPR = 1000, 128
# The no-argument run's extra configuration: a8w8_ptpc and the post-GEMM2 norm on
# Muse Spark's layer (EP8 only), kept short.
MUSE_CI_CASE = {
    "world": 8,
    "model": "Muse-Spark",
    "quant": "a8w8_ptpc",
    "norm": True,
    "tokens": WORLD_TOKENS[8][1:],
    "graph": [False],
    "x_quant": ["per_1x128"],
    "mtpr": [],
}
# Bound on |out - ref| / rms(reference row) over every element of a routed row. The
# kernels quantize x and the gemm1 output to fp8 e4m3 (3 mantissa bits): the largest
# error measured over all cases is 0.31 (8 x 8192 tokens to one rank).
ATOL = 0.5
# A rank whose case makes no progress for this long fails the test: the kernels spin on
# their peers, so a protocol bug hangs every rank instead of raising. The window restarts
# when a layer is built, when a case starts (before its reference) and after each path.
HANG_S = 300
NORM_EPS = 1e-6  # --norm's RMSNorm epsilon
# run_perftest times with CUDA events: under the torch profiler a rank can stall between
# two graph-replayed kernels while its peers spin on it.
PERF = {"num_iters": 20, "num_warmup": 2, "use_cuda_event": True}

# This rank's layer and reference weights (set by _worker; @benchmark logs every
# argument of a test function as a table column, so they are not arguments).
_STATE = {}


def _free_port():
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _use_model(name, world=None, redundant=0):
    """Point the layer shape (H, I, E, TOPK, ACT, SWIGLU_LIMIT, E_LOCAL) at ``name``'s
    over ``world`` ranks (None: as it is), with ``redundant`` more experts."""
    global H, I, E, TOPK, ACT, SWIGLU_LIMIT, E_LOCAL, WORLD
    if world is not None:
        WORLD = int(world)
    H, I, E, TOPK, ACT, SWIGLU_LIMIT = MODELS[name]
    E += int(redundant)
    E_LOCAL = E // WORLD


def _skip_reason(model="DeepSeek-V4-Flash", quant="a8w4"):
    gfx = get_gfx_runtime()
    if gfx != "gfx942":
        return f"MegaMoEGfx942 runs on gfx942, this is {gfx}"
    if torch.cuda.device_count() < WORLD:
        return f"needs {WORLD} GPUs, found {torch.cuda.device_count()}"
    try:
        import mori.shmem  # noqa: F401
    except ImportError:
        return "needs mori"
    from aiter.ops.flydsl.kernels.mega_moe_gfx942 import eligible

    shape = {
        "world_size": WORLD,
        "model_dim": H,
        "inter_dim": I,
        "experts": E,
        "topk": TOPK,
    }
    if not eligible(**shape, act=ACT, quant=quant):
        return f"MegaMoEGfx942 does not run {model}'s {quant} layer on this device"
    return None


def _make_weights(rank):
    """This rank's experts: the standard a16w4 preshuffle (gate_up=False, as sglang
    loads them) and the fp32 dequantized weights for the reference."""
    if _STATE.get("quant") == "a8w8_ptpc":
        return _make_weights_ptpc(rank)
    gen = torch.Generator(device="cuda").manual_seed(1000 + rank)
    quant = aiter.get_torch_quant(aiter.QuantType.per_1x32)
    w1 = torch.randn(
        (E_LOCAL, 2 * I, H), dtype=dtypes.bf16, device="cuda", generator=gen
    )
    w1_q, w1_scale = quant(w1.mul_(H**-0.25), quant_dtype=dtypes.fp4x2)
    w2 = torch.randn((E_LOCAL, H, I), dtype=dtypes.bf16, device="cuda", generator=gen)
    w2_q, w2_scale = quant(w2.mul_(I**-0.25), quant_dtype=dtypes.fp4x2)
    del w1, w2
    kernel = (
        shuffle_weight_a16w4(w1_q, 16, False),
        shuffle_scale_a16w4(w1_scale, E_LOCAL, False),
        shuffle_weight_a16w4(w2_q, 16, False),
        shuffle_scale_a16w4(w2_scale, E_LOCAL, False),
    )

    def dequant(q, scale, rows, cols):
        values = fp4_utils.mxfp4_to_f32(q).view(E_LOCAL, rows, cols)
        scales = fp4_utils.e8m0_to_f32(scale).view(E_LOCAL, rows, cols // 32)
        return values * scales.repeat_interleave(32, dim=-1)

    ref = (dequant(w1_q, w1_scale, 2 * I, H), dequant(w2_q, w2_scale, H, I))
    return kernel, ref


def _make_weights_ptpc(rank):
    """FP8 experts with f32 per-output-channel scales [E, N, 1] in aiter's (16, 16)
    preshuffle, as vLLM's PTPC FP8 checkpoints load for aiter, and the fp32 dequantized
    weights for the reference. About 3% of the channels have scale 0 over non-zero
    bytes, which must contribute nothing."""
    gen = torch.Generator(device="cuda").manual_seed(1000 + rank)
    fp8_max = torch.finfo(dtypes.fp8).max

    def channel_quant(rows, cols):
        w = torch.randn((E_LOCAL, rows, cols), device="cuda", generator=gen)
        w.mul_(cols**-0.25)
        off = torch.rand((E_LOCAL, rows), device="cuda", generator=gen).lt(0.03)
        scale = (w.abs().amax(dim=2) / fp8_max).masked_fill(off, 0.0)
        q = (w / scale.clamp_min(1e-30)[:, :, None]).to(dtypes.fp8)
        del w
        junk = torch.rand(q.shape, device="cuda", generator=gen).mul_(2).sub_(1)
        q = torch.where(off[:, :, None], junk.to(dtypes.fp8), q)
        return q, scale[:, :, None], q.float() * scale[:, :, None]

    w1, w1_scale, w1_ref = channel_quant(2 * I, H)
    w2, w2_scale, w2_ref = channel_quant(H, I)
    kernel = (
        shuffle_weight(w1, layout=(16, 16)),
        w1_scale,
        shuffle_weight(w2, layout=(16, 16)),
        w2_scale,
    )
    return kernel, (w1_ref, w2_ref)


def _make_inputs(tokens, rank, seed, routing="uniform", padding=True):
    """x bf16 [T, H], route weights f32 [T, k], ids int64 [T, k] of this rank's T rows
    (k = TOPK). ``routing``: "uniform" (top-k of random scores) or "all_to_one" (k of
    rank 0's experts per row). ``padding``: the last row is sglang padding (every id ==
    experts), the one before has no route (-1), row 0 has invalid slots (-1, experts and
    +-2^32, which become expert 0 if narrowed to int32 unchecked), and with 4 rows or
    more row 1's x holds a NaN."""
    n = tokens[rank]
    gen = torch.Generator(device="cuda").manual_seed(seed * WORLD + rank)
    x = torch.randn((n, H), dtype=dtypes.bf16, device="cuda", generator=gen)
    scores = torch.randn((n, E), device="cuda", generator=gen)
    values, ids = torch.topk(scores, TOPK, dim=-1)
    if routing == "all_to_one":
        order = torch.rand((n, E_LOCAL), device="cuda", generator=gen).argsort(dim=-1)
        ids = order[:, :TOPK]
    if padding and n >= 3:
        ids[-1] = E
        ids[-2] = -1
        ids[0, 1], ids[0, 2], ids[0, 3], ids[0, 4] = -1, 2**32, -(2**32), E
    if padding and n >= 4:
        x[1, 5] = float("nan")
    return x, values.softmax(dim=-1), ids


def _gather(t, tokens):
    """Every rank's rows of ``t``, concatenated in rank order."""
    buf = t.new_zeros((max(tokens), *t.shape[1:]))
    buf[: t.shape[0]] = t
    parts = [torch.empty_like(buf) for _ in range(WORLD)]
    dist.all_gather(parts, buf)
    return torch.cat([p[:n] for p, n in zip(parts, tokens)])


@torch.no_grad()
def run_torch(x, wts, ids, tokens, rank, ref_weights):
    """fp32 reference: this rank's experts on every rank's rows, summed over ranks; with
    ``--norm`` each route's row normalized before the weighted sum. Returns this rank's
    rows and the number of routes of all ranks."""
    x_all, wts_all, ids_all = (_gather(t, tokens) for t in (x, wts, ids))
    w1, w2 = ref_weights
    out = torch.zeros((x_all.shape[0], H), dtype=torch.float32, device=x.device)
    for e in range(E_LOCAL):
        rows, slots = torch.nonzero(ids_all == rank * E_LOCAL + e, as_tuple=True)
        if not rows.numel():
            continue
        inp = x_all[rows].float()
        gate = inp @ w1[e, :I].T
        up = inp @ w1[e, I:].T
        if SWIGLU_LIMIT > 0:
            gate = gate.clamp(max=SWIGLU_LIMIT)
            up = up.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
        act = F.silu(gate) * up
        down = act @ w2[e].T
        gain = _STATE.get("norm")
        if gain is not None:
            # GEMM2 stores each route's row in bf16; the combine normalizes it in fp32.
            down = down.bfloat16().float() * (1.0 + gain.float())
            down = down * torch.rsqrt(down.pow(2).mean(-1, keepdim=True) + NORM_EPS)
        out.index_add_(0, rows, down * wts_all[rows, slots, None])
    dist.all_reduce(out)
    start = sum(tokens[:rank])
    routes = int(((ids_all >= 0) & (ids_all < E)).sum())
    return out[start : start + x.shape[0]], routes


def _all_max(value):
    t = torch.tensor([float(value)], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t)


def _check(name, out, ref, routed):
    """-> (mismatch fraction, max |out - ref| / rms(reference row)), worst rank. A row
    whose reference is not finite (its x holds a NaN) is not compared: it must come out
    not finite."""
    out = out.float()
    nan_in = ~torch.isfinite(ref).all(dim=-1)
    ok = routed & ~nan_in
    rms = ref[ok].pow(2).mean(dim=-1, keepdim=True).sqrt()
    finite = torch.isfinite(out[nan_in]).all(dim=-1).float()
    # Rows without a route must come out as zeros, not as stale values.
    err = sum(
        checkAllclose(want, got, rtol=0, atol=tol, msg=f"{name} {rows}: ")
        for rows, want, got, tol in (
            ("routed rows", ref[ok] / rms, out[ok] / rms, ATOL),
            ("rows without a route", torch.zeros_like(out[~routed]), out[~routed], 0),
            ("rows with a NaN input not finite", torch.zeros_like(finite), finite, 0),
        )
    )
    worst = ((out[ok] - ref[ok]) / rms).abs().max() if ok.any() else 0.0
    return _all_max(err), _all_max(worst)


def _perf(tokens, rank, routes):
    """(FLOPs, bytes) per GPU: every route's two GEMMs; the local experts' weights
    (fp4 + e8m0 scales, or fp8), this rank's bf16 rows in and out, and the fp8 rows it
    receives."""
    flops = 2 * routes * 3 * H * I / WORLD
    weight_bytes = 1 / 2 + 1 / 32 if _STATE["quant"] == "a8w4" else 1
    nbytes = (
        E_LOCAL * 3 * H * I * weight_bytes
        + 2 * tokens[rank] * H * 2
        + routes / WORLD * H
    )
    return flops, nbytes


def _prequant(x, x_quant):
    """``forward_prequant``'s input: x quantized by aiter's per_1x128 fp8 quant (or
    per_Token: the layer's ``x_quant`` "per_token")."""
    token = x_quant == "per_token"
    if not x.shape[0]:
        return x.new_empty(x.shape, dtype=dtypes.fp8), x.new_empty(
            (0, 1 if token else H // 128), dtype=torch.float32
        )
    kind = aiter.QuantType.per_Token if token else aiter.QuantType.per_1x128
    return aiter.get_torch_quant(kind)(x, quant_dtype=dtypes.fp8)


def _run_paths(mega, tokens, paths, inputs, stale, graph, ret):
    """Run each of ``paths`` on ``mega`` with ``inputs`` (after one call on ``stale``
    inputs, so a row the call does not write keeps a stale value) and check it against
    the fp32 reference; fills ``ret``."""
    rank = _STATE["rank"]
    x, wts, ids = inputs
    _STATE["beat"] = time.monotonic()
    ref, routes = run_torch(x, wts, ids, tokens, rank, _STATE["ref_weights"])
    _STATE["beat"] = time.monotonic()
    routed = ((ids >= 0) & (ids < E)).any(dim=-1)
    flops, nbytes = _perf(tokens, rank, routes)
    gain = _STATE.get("norm")
    norm = {}
    if gain is not None:
        norm = {"post_gemm2_rms_weight": gain, "post_gemm2_rms_eps": NORM_EPS}
    for path in paths:

        def call(x, wts, ids, path=path):
            if path == "small":
                return mega.forward_small_m(x, wts, ids, max_tokens=max(tokens))
            if path == "main":
                return mega.forward(x, wts, ids, route="main", **norm)
            if path == "hybrid pq":
                xq = _prequant(x, mega.x_quant)
                return mega.forward_prequant(*xq, wts, ids, **norm)
            # "hybrid": sglang's call, without counts or route
            return mega.forward(x, wts, ids, **norm)

        cuda_graph = None
        if graph:
            static = [t.clone() for t in stale]
            call(*static)
            torch.cuda.synchronize()
            cuda_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cuda_graph):
                out = call(*static)
            cuda_graph.replay()
            for dst, src in zip(static, inputs):
                dst.copy_(src)
            _, us = run_perftest(cuda_graph.replay, **PERF)
        else:
            call(*stale)
            out, us = run_perftest(call, *inputs, **PERF)
        torch.cuda.synchronize()
        _STATE["beat"] = time.monotonic()
        name = f"{mega.x_quant} {path} {'graph' if graph else 'eager'} {tokens}"
        err, worst = _check(name, out, ref, routed)
        us = _all_max(us)
        ret[f"{path} us"] = us
        ret[f"{path} TFLOPS"] = flops / us / 1e6
        ret[f"{path} TB/s"] = nbytes / us / 1e6
        ret[f"{path} err"] = err
        ret[f"{path} max_err"] = worst
        del cuda_graph
    for path in paths:
        assert ret[f"{path} err"] == 0, (
            f"{mega.x_quant} {path} {tokens}: {ret[f'{path} err']:.2%} of elements "
            "outside the tolerance, max |out - ref| / rms "
            f"{ret[f'{path} max_err']:.3f} (atol {ATOL})"
        )
    return ret


@benchmark()
def test_mega_moe_gfx942(x_quant, tokens, graph):
    """``x_quant``: the layer's x quant; ``tokens``: rows per rank (the same tuple on
    every rank); ``graph``: replay a captured CUDA graph instead of eager calls. A
    decode batch (at most small_M's rows on every rank) runs small_M, any other main,
    the hybrid path and the hybrid path on x quantized beforehand ("hybrid pq")."""
    rank, mega = _STATE["rank"], _STATE["layers"][x_quant]
    seed = _STATE["case"] = _STATE.get("case", 0) + 2
    inputs = _make_inputs(tokens, rank, seed)
    stale = _make_inputs(tokens, rank, seed + 1, padding=False)
    if max(tokens) <= mega.small_m_mtpr:
        paths = ["small"]
    else:
        paths = ["main", "hybrid", "hybrid pq"]
    ret = {"gfx": get_gfx_runtime()}
    return _run_paths(mega, tokens, paths, inputs, stale, graph, ret)


@benchmark()
def test_mega_moe_gfx942_capacity(mtpr, routing):
    """Every rank brings ``mtpr`` (the layer's max_tok_per_rank) rows; ``routing``:
    "uniform" or "all_to_one" (every route of every rank to rank 0). At 16384 on 8 ranks
    the receive rows take 3 to 4 GiB (the wide kernels); all_to_one fills past 2 GiB.
    Past ExtendRuntime.big_tokens rows the main path (on MI300X the hybrid path too) runs
    its cached-W variant."""
    rank, mega = _STATE["rank"], _STATE["capacity"]
    tokens = (mtpr,) * WORLD
    seed = _STATE["case"] = _STATE.get("case", 0) + 2
    inputs = _make_inputs(tokens, rank, seed, routing, padding=False)
    stale = _make_inputs(tokens, rank, seed + 1, padding=False)
    ret = {"gfx": get_gfx_runtime()}
    return _run_paths(mega, tokens, ["main", "hybrid"], inputs, stale, False, ret)


# Rows one expert of the first and of the last rank receive in test_hybrid_tails: around
# 128, the main tasks' 96 and 112-row variants, host.HYBRID_TAIL_MIN (below 256 rows 160
# on MI300X, 192 on MI308X; past them 128 on MI300X, 192 on MI308X) and 256 and
# multiples of 256 past them.
HYBRID_ROWS = (1, 64, 96, 97, 112, 113, 127, 128, 129, 160, 161, 192, 193, 200, 255)
HYBRID_ROWS += (256, 257, 300, 384, 385, 416, 417, 448, 449, 511, 512, 513, 700)


def test_hybrid_tails(x_quant):
    """The hybrid path around its split of an expert's rows into 256-row large_M
    tasks and 128-row main tasks, on the layer of ``x_quant``: experts k of the first
    and of the last rank receive HYBRID_ROWS[k] rows each, from every rank (rank r sends
    1/WORLD of them, the first ranks one more), and row 1 of x holds a NaN; the main path
    on the same rows."""
    rank, mega = _STATE["rank"], _STATE["layers"][x_quant]
    experts = list(range(len(HYBRID_ROWS)))
    experts += [(WORLD - 1) * E_LOCAL + k for k in range(len(HYBRID_ROWS))]
    rows = list(HYBRID_ROWS) * 2
    lists = []
    for r in range(WORLD):
        sent = [
            e
            for e, n in zip(experts, rows)
            for _ in range(n // WORLD + (r < n % WORLD))
        ]
        lists.append(sent)
    # Column-major fill of the sorted list: an expert's routes (at most T) go to
    # distinct rows.
    tokens = tuple(-(-len(s) // TOPK) for s in lists)
    n = tokens[rank]
    ids = torch.full((n * TOPK,), -1, dtype=torch.int64)
    ids[: len(lists[rank])] = torch.tensor(lists[rank], dtype=torch.int64)
    ids = ids.view(TOPK, n).T.contiguous().cuda()
    seed = _STATE["case"] = _STATE.get("case", 0) + 2
    # padding: row 1 of x holds a NaN (the ids are the ones above)
    x, wts, _ = _make_inputs(tokens, rank, seed)
    stale = _make_inputs(tokens, rank, seed + 1, padding=False)
    _run_paths(mega, tokens, ["main", "hybrid"], (x, wts, ids), stale, False, {})


def _layer(rank, weights, mtpr, small_mtpr=SMALL_MTPR, policy=None, x_quant=None):
    """``small_mtpr``: small_M's tokens per rank (0: none); ``policy``: the RoutePolicy
    the instance picks paths with (None: its layer's measured one); ``x_quant``: x's FP8
    quant (None: _STATE's, else per 1x128). a8w8_ptpc and ``--norm`` have no small_M."""
    from aiter.ops.flydsl.kernels.mega_moe_gfx942 import MegaMoEGfx942

    w1, w1_scale, w2, w2_scale = weights
    if not _STATE["small"]:
        small_mtpr = 0
    mega = MegaMoEGfx942(
        rank=rank,
        world_size=WORLD,
        model_dim=H,
        inter_dim=I,
        experts=E,
        topk=TOPK,
        w1=w1,
        w1_scale=w1_scale,
        w2=w2,
        w2_scale=w2_scale,
        max_tok_per_rank=mtpr,
        act=ACT,
        swiglu_limit=SWIGLU_LIMIT,
        quant=_STATE["quant"],
        small_m_mtprs=(small_mtpr,),
        route_policy=policy,
        x_quant=x_quant or _STATE.get("x_quant", "per_1x128"),
        post_gemm2_rmsnorm=_STATE.get("norm") is not None,
        post_gemm2_rms_zero_centered=True,
    )
    mega.bind_weights(w1, w1_scale, w2, w2_scale)
    _STATE["beat"] = time.monotonic()
    return mega


def test_refusals(shuffled):
    """What the layer refuses before it allocates or launches anything: a
    max_tok_per_rank past the plan kernels' routes, a call of more rows than
    max_tok_per_rank, x of another width or dtype on small_M; and what prepare_weights
    refuses of ``shuffled`` (this rank's weights). a8w4: NaN scales (e8m0 0xFF, which
    the fd2 form cannot hold; every scale, so that no other check can refuse them) and a
    32-K group of nonzero weights more than 11 binades below its channel's largest
    scale, which the kernels' FP8 decode would flush. a8w8_ptpc: W of another dtype, a
    scale count other than one per output channel, scales on another device than W,
    negative or NaN scales. ``--norm``: a call without the norm weight or with one of
    another width or dtype, and a layer with small_M."""
    from aiter.ops.flydsl.kernels.mega_moe_gfx942 import MegaMoEGfx942

    rank, mega = _STATE["rank"], next(iter(_STATE["layers"].values()))
    n = MTPR + 1
    x = torch.zeros((n, H), dtype=dtypes.bf16, device="cuda")
    wts = torch.zeros((n, TOPK), dtype=torch.float32, device="cuda")
    ids = torch.zeros((n, TOPK), dtype=torch.int32, device="cuda")
    small = {"max_tokens": 1}
    gain = _STATE.get("norm")
    norm = {} if gain is None else {"post_gemm2_rms_weight": gain}
    w1, w1_scale, w2, w2_scale = shuffled
    cases = {
        "max_tok_per_rank=32768": (
            ValueError,
            lambda: _layer(rank, _STATE["weights"], 32768, small_mtpr=0),
        ),
        "forward past max_tok_per_rank": (
            ValueError,
            lambda: mega.forward(x, wts, ids, **norm),
        ),
    }
    if _STATE["small"]:
        cases["forward_small_m with x of half width"] = (
            ValueError,
            lambda: mega.forward_small_m(x[:1, : H // 2], wts[:1], ids[:1], **small),
        )
        cases["forward_small_m with f32 x"] = (
            TypeError,
            lambda: mega.forward_small_m(x[:1].float(), wts[:1], ids[:1], **small),
        )
    if _STATE["quant"] == "a8w4":
        nan_scale, low_scale = w1_scale.clone(), w1_scale.clone()
        nan_scale.view(torch.uint8).fill_(0xFF)
        # e8m0 0 (2^-127): far more than 11 binades below its channel's other groups
        low_scale.view(torch.uint8).view(-1)[0] = 0
        cases["prepare_weights with NaN scales"] = (
            ValueError,
            lambda: MegaMoEGfx942.prepare_weights(w1, nan_scale, w2, w2_scale),
        )
        cases["prepare_weights with a group it would flush"] = (
            ValueError,
            lambda: MegaMoEGfx942.prepare_weights(w1, low_scale, w2, w2_scale),
        )
    else:
        for name, kwargs in {
            "bf16 W": {"w1": w1.to(dtypes.bf16)},
            "a scale per 128 channels": {"w1_scale": w1_scale[:, ::128]},
            "scales on the CPU": {"w1_scale": w1_scale.cpu()},
            "a negative scale": {"w2_scale": -w2_scale},
            "a NaN scale": {"w2_scale": w2_scale * float("nan")},
        }.items():
            args = {"w1": w1, "w1_scale": w1_scale, "w2": w2, "w2_scale": w2_scale}
            args.update(kwargs, quant=_STATE["quant"])
            cases[f"prepare_weights with {name}"] = (
                (TypeError, ValueError),
                lambda args=args: MegaMoEGfx942.prepare_weights(**args),
            )
    if gain is not None:
        for name, weight in {
            "no norm weight": None,
            "a norm weight of half the width": gain[: H // 2],
            "an f32 norm weight": gain.float(),
        }.items():
            cases[f"forward with {name}"] = (
                ValueError,
                lambda w=weight: mega.forward(
                    x[:1], wts[:1], ids[:1], post_gemm2_rms_weight=w
                ),
            )
        cases["post_gemm2_rmsnorm with small_M"] = (
            ValueError,
            lambda: MegaMoEGfx942(
                rank=rank,
                world_size=WORLD,
                model_dim=H,
                inter_dim=I,
                experts=E,
                topk=TOPK,
                w1=mega._W["w1"],
                w1_scale=mega._W["w1_scale"],
                w2=mega._W["w2"],
                w2_scale=mega._W["w2_scale"],
                max_tok_per_rank=MTPR,
                act=ACT,
                quant=_STATE["quant"],
                small_m_mtprs=(SMALL_MTPR,),
                post_gemm2_rmsnorm=True,
            ),
        )
    for name, (error, call) in cases.items():
        try:
            call()
        except error:
            continue
        raise AssertionError(f"{name}: no {error}")


def test_rebind_releases_scales():
    """Rebinding the layer's W with new scales, then its own again, leaves none of the
    superseded scales alive: the weight cache refers to the tensors it checked only
    weakly (a8w8_ptpc's per-channel factors are the scales themselves)."""
    mega = next(iter(_STATE["layers"].values()))
    w1, w1_scale, w2, w2_scale = _STATE["weights"]
    refs = []
    for _ in range(3):
        scales = (w1_scale.clone(), w2_scale.clone())
        mega.bind_weights(w1, scales[0], w2, scales[1])
        refs += [weakref.ref(t) for t in scales]
        del scales
    mega.bind_weights(w1, w1_scale, w2, w2_scale)
    gc.collect()
    alive = sum(r() is not None for r in refs)
    assert not alive, f"{alive} of {len(refs)} superseded scales still alive"


def _markdown(df, index=True, floatfmt="g"):
    """``df`` as a markdown table, or as plain text without tabulate (which
    DataFrame.to_markdown needs and aiter does not require): only rank 0 prints, and
    an error there would leave the other ranks waiting in the next collective."""
    try:
        return df.to_markdown(index=index, floatfmt=floatfmt)
    except ImportError:
        return df.to_string(index=index, float_format=lambda v: format(v, floatfmt))


def _summary(title, rows, rank):
    if rank == 0 and rows:
        aiter.logger.info(
            "%s summary (markdown):\n%s",
            title,
            _markdown(pd.DataFrame(rows), index=False),
        )


def _watchdog(rank):
    while True:
        time.sleep(10)
        if time.monotonic() - _STATE["beat"] > HANG_S:
            print(
                f"rank {rank}: no progress for {HANG_S} s, a kernel hangs", flush=True
            )
            os._exit(1)


def _worker(rank, port, args):
    _use_model(args.model, args.world, args.redundant)
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "localhost", str(port)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "cpu:gloo,cuda:nccl", rank=rank, world_size=WORLD, device_id=device
    )
    import mori.shmem as ms

    torch._C._distributed_c10d._register_process_group("default", dist.group.WORLD)
    ms.shmem_torch_process_group_init("default")
    if rank:
        aiter.logger.setLevel(logging.WARNING)
    _STATE["beat"] = time.monotonic()
    threading.Thread(target=_watchdog, args=(rank,), daemon=True).start()
    try:
        from aiter.ops.flydsl.kernels.mega_moe_gfx942 import MegaMoEGfx942

        _STATE["quant"] = args.quant
        _STATE["small"] = args.quant == "a8w4" and not args.norm
        if args.norm:
            gen = torch.Generator(device="cuda").manual_seed(7)
            gain = torch.randn(H, device="cuda", generator=gen).mul_(0.1)
            _STATE["norm"] = gain.to(dtypes.bf16)
        shuffled, ref_weights = _make_weights(rank)
        weights = MegaMoEGfx942.prepare_weights(*shuffled, quant=args.quant)
        _STATE.update(rank=rank, weights=weights, ref_weights=ref_weights)
        # an instance per x quant, each with every path
        _STATE["layers"] = {
            q: _layer(rank, weights, MTPR, x_quant=q) for q in args.x_quant
        }
        test_refusals(shuffled)
        test_rebind_releases_scales()
        del shuffled
        cases = itertools.product(args.x_quant, args.tokens, args.graph)
        rows = [test_mega_moe_gfx942(*case) for case in cases]
        title = (
            f"MegaMoEGfx942 {args.quant} {args.model}"
            + (f" +{args.redundant} experts" if args.redundant else "")
            + (", post-GEMM2 RMSNorm" if args.norm else "")
        )
        _summary(f"{title}, max_tok_per_rank {MTPR}", rows, rank)
        for x_quant in args.x_quant:
            test_hybrid_tails(x_quant)
        rows = []
        for mtpr in args.mtpr:
            # the main and hybrid paths on one instance's buffers, no small_M, x
            # quantized as the first instance's
            _STATE["capacity"] = _layer(
                rank, weights, mtpr, small_mtpr=0, x_quant=args.x_quant[0]
            )
            rows += [
                test_mega_moe_gfx942_capacity(mtpr, routing) for routing in args.routing
            ]
        _summary(f"{title} at full capacity", rows, rank)
    except BaseException:
        # The teardown below waits for every rank: print the error before it.
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        torch.cuda.synchronize()
        dist.barrier()
        ms.shmem_finalize()
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="MegaMoEGfx942 on 8 (or 4) GPUs",
    )
    parser.add_argument(
        "-w",
        "--world",
        type=int,
        nargs="*",
        choices=sorted(WORLD_TOKENS),
        default=[8],
        help="EP ranks (GPUs): the experts split over them",
    )
    parser.add_argument(
        "--model",
        nargs="*",
        choices=list(MODELS),
        default=["DeepSeek-V4-Flash"],
        help="whose MoE layer, split over the ranks",
    )
    parser.add_argument(
        "--redundant",
        type=int,
        nargs="*",
        default=[0],
        help="experts added to the layer, as redundant copies of experts are (the "
        "sum a multiple of --world)",
    )
    parser.add_argument(
        "-t",
        "--tokens",
        type=dtypes.str2tuple,
        nargs="*",
        default=None,
        help=f"rows of each rank (at most {MTPR}), e.g. -t 37,1,128,5,0,100,7,77 "
        "(default: WORLD_TOKENS)",
    )
    parser.add_argument(
        "-g",
        "--graph",
        type=dtypes.str2bool,
        nargs="*",
        default=[False, True],
        help="replay a captured CUDA graph (1) or call eagerly (0)",
    )
    parser.add_argument(
        "-m",
        "--mtpr",
        type=int,
        nargs="*",
        default=[16384],
        help="max_tok_per_rank of the full-capacity layers (16384, the plan kernels' "
        "limit: there the receive rows pass 2 GiB on 8 ranks, and on 4 at top-8, the "
        "wide kernels)",
    )
    parser.add_argument(
        "-r",
        "--routing",
        nargs="*",
        choices=["uniform", "all_to_one"],
        default=["all_to_one"],
        help="routing of the full-capacity calls (all_to_one: every route to rank 0)",
    )
    parser.add_argument(
        "--x-quant",
        nargs="*",
        choices=["per_1x128", "per_token"],
        default=["per_1x128", "per_token"],
        help="the layers' x (GEMM1 activation) FP8 quant, an instance each: per 1x128 "
        "or per token (at full capacity the first)",
    )
    parser.add_argument(
        "-q",
        "--quant",
        nargs="*",
        choices=["a8w4", "a8w8_ptpc"],
        default=["a8w4"],
        help="the experts: a8w4 (MXFP4) or a8w8_ptpc (FP8, per-channel scales)",
    )
    parser.add_argument(
        "--norm",
        action="store_true",
        help="the layers with the post-GEMM2 RMSNorm (Muse Spark's post-expert norm)",
    )
    args = parser.parse_args()
    runs = []
    sweep = itertools.product(args.world, args.model, args.redundant, args.quant)
    for world, model, redundant, quant in sweep:
        run = argparse.Namespace(**vars(args))
        run.world, run.model, run.redundant, run.quant = world, model, redundant, quant
        runs.append(run)
    if all(value == parser.get_default(key) for key, value in vars(args).items()):
        runs.append(argparse.Namespace(**{**vars(runs[0]), **MUSE_CI_CASE}))
    # one spawn of WORLD ranks per configuration
    for run in runs:
        world, model, redundant, quant = run.world, run.model, run.redundant, run.quant
        _use_model(model, world, redundant)
        if redundant < 0 or E % WORLD:
            parser.error(f"--redundant {redundant}: {E} experts over {WORLD} ranks")
        run.tokens = run.tokens or WORLD_TOKENS[WORLD]
        for tokens in run.tokens:
            ok = isinstance(tokens, tuple) and len(tokens) == WORLD
            if not ok or max(tokens) > MTPR:
                parser.error(f"--tokens takes {WORLD} counts <= {MTPR}, got {tokens}")
        reason = _skip_reason(model, quant)
        if reason:
            aiter.logger.warning(
                "test_mega_moe_gfx942 %s %s EP%d +%d skipped: %s",
                quant,
                model,
                world,
                redundant,
                reason,
            )
            continue
        mp.spawn(_worker, args=(_free_port(), run), nprocs=WORLD, join=True)


if __name__ == "__main__":
    main()
