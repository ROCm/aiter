# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""MegaMoEGfx942 accuracy and performance on 8 (``--world 4``: 4) GPUs, every output
against an fp32 reference. One instance holds every path (main and the hybrid path on
shared buffers, small_M); "measured", a second one, runs the path its layer's measured
policy picks. Both run eagerly and as a CUDA graph on ranks with different token counts,
padding rows, invalid slots and a NaN row; the test functions' docstrings say what else
each checks. ``--world``, ``--model``, ``--redundant``, ``--x-quant`` (x quantized per
1x128 and per token by default) and ``--quant`` take lists (one spawn per
configuration). ``--quant a8w8_ptpc``: FP8 experts with per-output-channel scales
(vLLM's PTPC FP8), some channels of scale 0 over non-zero bytes; no small_M. ``--norm``:
the layers with the post-GEMM2 RMSNorm (Muse Spark's post-expert norm: sum_k w_k *
rms_norm((1 + g) * y_k), g a bf16 weight of 0.1 x randn); no small_M.

    python3 op_tests/multigpu_tests/test_mega_moe_gfx942.py
    HIP_VISIBLE_DEVICES=2,3,4,5 python3 op_tests/multigpu_tests/test_mega_moe_gfx942.py \\
        --world 4 --model DeepSeek-V4.1-Flash MiMo-V2.6-Flash
    python3 op_tests/multigpu_tests/test_mega_moe_gfx942.py --model Muse-Spark \\
        --quant a8w8_ptpc --norm
"""

import argparse
import itertools
import logging
import os
import socket
import sys
import threading
import time
import traceback

# max_tok_per_rank 16384: two layers of up to 4.3 GiB of the heap each (top-8).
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
# Rows per rank of the default cases and of test_tiny_activations, by world size: the
# ranks hold different counts, one holds none.
WORLD_TOKENS = {
    8: [(37, 1, 128, 5, 0, 100, 7, 77), (300, 1, 37, 999, 0, 128, 700, 64)],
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
# Bound on |out - ref| / rms(reference row) over every element of a routed row. The
# kernels quantize x and the gemm1 output to fp8 e4m3 (3 mantissa bits): the largest
# error measured over all cases is 0.31 (8 x 8192 tokens to one rank).
ATOL = 0.5
# x columns test_outlier_channels scales up: in different 128-column groups and
# 512-column quant units (-1: the last column)
OUTLIER_COLS = (3, 700, 2049, -1)
# test_outlier_channels' bound with x at +-2^16 on OUTLIER_COLS (w1 zero there), by the
# layers' x quant: per token every other value of the row falls into FP8's subnormals
# (a CPU emulation of the kernels' rounding, DeepSeek-V4-Flash, -V4.1-Flash and
# MiMo-V2.6-Flash, 1024 rows, 2 seeds: at most 0.34 per 1x128, 0.68 per token)
OUTLIER_ATOL = {"per_1x128": ATOL, "per_token": 1.0}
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


def _make_weights(rank, zero_cols=()):
    """This rank's experts: the standard a16w4 preshuffle (gate_up=False, as sglang
    loads them) and the fp32 dequantized weights for the reference; ``zero_cols``: K
    columns (x's) where w1 is zero."""
    if _STATE.get("quant") == "a8w8_ptpc":
        return _make_weights_ptpc(rank, zero_cols)
    gen = torch.Generator(device="cuda").manual_seed(1000 + rank)
    quant = aiter.get_torch_quant(aiter.QuantType.per_1x32)
    w1 = torch.randn(
        (E_LOCAL, 2 * I, H), dtype=dtypes.bf16, device="cuda", generator=gen
    )
    w1[:, :, list(zero_cols)] = 0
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


def _make_weights_ptpc(rank, zero_cols=()):
    """FP8 experts with f32 per-output-channel scales [E, N, 1] in aiter's (16, 16)
    preshuffle, as vLLM's PTPC FP8 checkpoints load for aiter, and the fp32 dequantized
    weights for the reference. About 3% of the channels have scale 0 over non-zero
    bytes, which must contribute nothing."""
    gen = torch.Generator(device="cuda").manual_seed(1000 + rank)
    fp8_max = torch.finfo(dtypes.fp8).max

    def channel_quant(rows, cols, zero=()):
        w = torch.randn((E_LOCAL, rows, cols), device="cuda", generator=gen)
        w.mul_(cols**-0.25)[:, :, list(zero)] = 0
        off = torch.rand((E_LOCAL, rows), device="cuda", generator=gen).lt(0.03)
        scale = (w.abs().amax(dim=2) / fp8_max).masked_fill(off, 0.0)
        q = (w / scale.clamp_min(1e-30)[:, :, None]).to(dtypes.fp8)
        del w
        junk = torch.rand(q.shape, device="cuda", generator=gen).mul_(2).sub_(1)
        q = torch.where(off[:, :, None], junk.to(dtypes.fp8), q)
        return q, scale[:, :, None], q.float() * scale[:, :, None]

    w1, w1_scale, w1_ref = channel_quant(2 * I, H, zero_cols)
    w2, w2_scale, w2_ref = channel_quant(H, I)
    kernel = (
        shuffle_weight(w1, layout=(16, 16)),
        w1_scale,
        shuffle_weight(w2, layout=(16, 16)),
        w2_scale,
    )
    return kernel, (w1_ref, w2_ref)


def test_prepare_weights_ptpc_checks():
    """prepare_weights(..., quant="a8w8_ptpc") takes vLLM's [E, N, 1] scales as views
    of the same storage and refuses W of another dtype, a scale count other than one
    per output channel, scales on another device than W, and negative or non-finite
    scales. A one-expert layer, H 512, I 256."""
    from aiter.ops.flydsl.kernels.mega_moe_gfx942 import MegaMoEGfx942

    w1 = torch.zeros((1, 512, 512), dtype=dtypes.fp8, device="cuda")
    w2 = torch.zeros((1, 512, 256), dtype=dtypes.fp8, device="cuda")
    s1 = torch.ones((1, 512, 1), dtype=torch.float32, device="cuda")
    s2 = torch.ones((1, 512, 1), dtype=torch.float32, device="cuda")

    def prepare(**kwargs):
        args = {"w1": w1, "w1_scale": s1, "w2": w2, "w2_scale": s2, **kwargs}
        return MegaMoEGfx942.prepare_weights(**args, quant="a8w8_ptpc")

    out = prepare()
    assert out[0] is w1 and out[1].data_ptr() == s1.data_ptr(), "copied in place"
    for why, kwargs in {
        "bf16 W": {"w1": w1.to(dtypes.bf16)},
        "a scale per 128 channels": {"w1_scale": s1[:, ::128]},
        "scales on the CPU": {"w1_scale": s1.cpu()},
        "a negative scale": {"w2_scale": -s2},
        "a NaN scale": {"w2_scale": s2 * float("nan")},
    }.items():
        try:
            prepare(**kwargs)
        except (TypeError, ValueError):
            continue
        raise AssertionError(f"prepare_weights took {why}")


def test_prepare_weights_checks():
    """prepare_weights refuses scales on another device than W or of the wrong size
    (before it launches anything on them), NaN scales (e8m0 0xFF, which the fd2 form
    cannot hold), and MXFP4 weights that the kernels' FP8 decode would flush: a 32-K
    group 12 binades below its output channel's largest scale must hold only zeros. A
    one-expert layer, H 512, I 256."""
    from aiter.ops.flydsl.kernels.mega_moe_gfx942 import MegaMoEGfx942

    quant = aiter.get_torch_quant(aiter.QuantType.per_1x32)
    gen = torch.Generator(device="cuda").manual_seed(7)
    layer = []
    for rows, cols in ((512, 512), (512, 256)):
        w = torch.randn(
            (1, rows, cols), dtype=dtypes.bf16, device="cuda", generator=gen
        )
        layer.append(quant(w, quant_dtype=dtypes.fp4x2))

    def prepare(w1_scale=None):
        (w1, s1), (w2, s2) = layer
        return MegaMoEGfx942.prepare_weights(
            shuffle_weight_a16w4(w1, 16, False),
            shuffle_scale_a16w4(s1, 1, False) if w1_scale is None else w1_scale,
            shuffle_weight_a16w4(w2, 16, False),
            shuffle_scale_a16w4(s2, 1, False),
        )

    def refused(why, **kwargs):
        try:
            prepare(**kwargs)
        except ValueError as err:
            assert why in str(err), err
        else:
            raise AssertionError(f"prepare_weights took weights with {why}")

    w1, s1 = layer[0]
    s1_shuffled = shuffle_scale_a16w4(s1, 1, False)
    refused("one GPU", w1_scale=s1_shuffled.cpu())
    refused("scale bytes", w1_scale=s1_shuffled.view(-1)[:-16])
    nan_scale = s1_shuffled.clone()
    # all scales NaN: every channel's maximum is 0xFF, so the distance checks pass
    nan_scale.view(torch.uint8).fill_(0xFF)
    refused("NaN", w1_scale=nan_scale)
    codes = s1.view(torch.uint8).view(512, 512 // 32)
    codes[0, 0], codes[0, 1] = 130, 130 - 12  # w1 row 0: group 1 is 12 binades down
    refused("binades")
    w1.view(torch.uint8)[0, 0, 16:32] = 0  # row 0, K 32..63: group 1 all zero
    prepare()


def _make_inputs(tokens, rank, seed, routing="uniform", padding=True):
    """x bf16 [T, H], route weights f32 [T, k], ids int64 [T, k] of this rank's T rows
    (k = TOPK). ``routing``: "uniform" (top-k of random scores), "all_to_one" (k of
    rank 0's experts per row) or "first_experts" (k of the first ceil(k / WORLD)
    experts of every rank, which then get many rows each). ``padding``: the last row is
    sglang padding (every id == experts), the one before has no route (-1), row 0 has
    invalid slots (-1, experts and +-2^32, which become expert 0 if narrowed to int32
    unchecked), and with 4 rows or more row 1's x holds a NaN."""
    n = tokens[rank]
    gen = torch.Generator(device="cuda").manual_seed(seed * WORLD + rank)
    x = torch.randn((n, H), dtype=dtypes.bf16, device="cuda", generator=gen)
    scores = torch.randn((n, E), device="cuda", generator=gen)
    values, ids = torch.topk(scores, TOPK, dim=-1)
    if routing == "all_to_one":
        order = torch.rand((n, E_LOCAL), device="cuda", generator=gen).argsort(dim=-1)
        ids = order[:, :TOPK]
    elif routing == "first_experts":
        per = -(-TOPK // WORLD)
        first = torch.arange(WORLD * per, device="cuda")
        first = first // per * E_LOCAL + first % per
        order = torch.rand((n, len(first)), device="cuda", generator=gen).argsort(-1)
        ids = first[order[:, :TOPK]]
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
def run_torch(x, wts, ids, tokens, rank, ref_weights, gains=(0, 0)):
    """fp32 reference: this rank's experts on every rank's rows, summed over ranks.
    ``gains``: w1 and w2 scaled by 2^gains[0] and 2^gains[1] (``_scaled_weights``); with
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
        gate = inp @ w1[e, :I].T * 2.0 ** gains[0]
        up = inp @ w1[e, I:].T * 2.0 ** gains[0]
        if SWIGLU_LIMIT > 0:
            gate = gate.clamp(max=SWIGLU_LIMIT)
            up = up.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
        act = F.silu(gate) * up
        down = act @ w2[e].T * 2.0 ** gains[1]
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


def _check(name, out, ref, routed, atol=ATOL):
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
            ("routed rows", ref[ok] / rms, out[ok] / rms, atol),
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


def _prequant(x):
    """``forward_prequant``'s input: x quantized by aiter's per_1x128 fp8 quant (or
    per_Token: the layers' x_quant "per_token")."""
    token = _STATE.get("x_quant") == "per_token"
    if not x.shape[0]:
        return x.new_empty(x.shape, dtype=dtypes.fp8), x.new_empty(
            (0, 1 if token else H // 128), dtype=torch.float32
        )
    kind = aiter.QuantType.per_Token if token else aiter.QuantType.per_1x128
    return aiter.get_torch_quant(kind)(x, quant_dtype=dtypes.fp8)


def _run_paths(
    tokens,
    paths,
    inputs,
    stale,
    graph,
    ret,
    layers=None,
    gains=(0, 0),
    ref_weights=None,
    atol=ATOL,
):
    """Run each path on ``inputs`` (after one call on ``stale`` inputs, so a row the
    call does not write keeps a stale value) and check it; fills ``ret``. ``layers``:
    the instances by name ("full": every path but "measured", on the test's policy;
    "measured": the path its layer's measured policy picks), the test's by default;
    ``gains``: the weights' (``run_torch``); ``ref_weights``: the reference's (None: the
    test's); ``atol``: the bound on max |out - ref| / rms(reference row). "small" is
    dropped on an instance without small_M (a8w8_ptpc)."""
    rank = _STATE["rank"]
    layers = layers or _STATE["layers"]
    if not layers["full"].small_m_mtpr:
        paths = [path for path in paths if path != "small"]
    norm = {}
    if _STATE.get("norm") is not None:
        norm = {"post_gemm2_rms_weight": _STATE["norm"], "post_gemm2_rms_eps": NORM_EPS}
    if ref_weights is None:
        ref_weights = _STATE["ref_weights"]
    x, wts, ids = inputs
    _STATE["beat"] = time.monotonic()
    ref, routes = run_torch(x, wts, ids, tokens, rank, ref_weights, gains)
    _STATE["beat"] = time.monotonic()
    routed = ((ids >= 0) & (ids < E)).any(dim=-1)
    flops, nbytes = _perf(tokens, rank, routes)
    for path in paths:
        mega = layers["measured" if path == "measured" else "full"]
        prequant = path.endswith(" pq")
        picks = path.startswith("auto") or path == "measured"
        route = mega.route(tokens, prequant=prequant) if picks else ""

        def call(x, wts, ids, path=path, mega=mega, prequant=prequant, picks=picks):
            if path == "small":
                return mega.forward_small_m(x, wts, ids, max_tokens=max(tokens))
            if path.startswith("hybrid"):
                # "hybrid main": with the rows, which the test's policy runs as main
                # tasks only
                counts = tokens if path.startswith("hybrid main") else None
                kwargs = {"counts": counts, "route": "hybrid", **norm}
            elif picks:
                kwargs = {"counts": tokens, **norm}
            else:
                # the main path (a call without counts or route runs the hybrid path)
                kwargs = {"route": "main", **norm}
            if prequant:
                return mega.forward_prequant(*_prequant(x), wts, ids, **kwargs)
            return mega.forward(x, wts, ids, **kwargs)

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
        name = f"{path} {'graph' if graph else 'eager'} {tokens}"
        err, worst = _check(name, out, ref, routed, atol)
        us = _all_max(us)
        if route:
            ret[f"{path} route"] = route
        ret[f"{path} us"] = us
        ret[f"{path} TFLOPS"] = flops / us / 1e6
        ret[f"{path} TB/s"] = nbytes / us / 1e6
        ret[f"{path} err"] = err
        ret[f"{path} max_err"] = worst
        del cuda_graph
    for path in paths:
        assert ret[f"{path} err"] == 0, (
            f"{path} {tokens}: {ret[f'{path} err']:.2%} of elements outside the "
            f"tolerance, max |out - ref| / rms {ret[f'{path} max_err']:.3f} "
            f"(atol {atol})"
        )
        if path.startswith("auto"):
            want = _expected_route(tokens, layers["full"], path.endswith(" pq"))
            got = ret[f"{path} route"]
            assert got == want, f"{path} {tokens}: picked {got}, expected {want}"
    return ret


def _expected_route(tokens, mega, prequant):
    """The path the test's policy gives ``tokens`` on ``mega``: small_M up to SMALL_MTPR
    rows on the busiest rank, else the main path (every call with counts on main tasks
    only)."""
    busiest = max(max(n, 1) for n in tokens)
    if busiest <= min(SMALL_MTPR, mega.small_m_mtpr) and not prequant:
        return "small_M"
    return "main"


@benchmark()
def test_mega_moe_gfx942(tokens, graph):
    """``tokens``: rows per rank (the same tuple on every rank); ``graph``: replay a
    captured CUDA graph instead of eager calls. Paths: main and hybrid (also on x
    quantized beforehand: "pq"), small, "auto" (the path the ranks' rows pick) and
    "measured" (the one the layer's measured policy picks, on another instance).
    """
    rank, layers = _STATE["rank"], _STATE["layers"]
    seed = _STATE["case"] = _STATE.get("case", 0) + 2
    inputs = _make_inputs(tokens, rank, seed)
    stale = _make_inputs(tokens, rank, seed + 1, padding=False)
    paths = ["main", "main pq", "hybrid", "hybrid pq"]
    # small_M takes decode batches only.
    if max(tokens) <= layers["full"].small_m_mtpr:
        paths.append("small")
    paths += ["auto", "auto pq", "measured"]
    return _run_paths(tokens, paths, inputs, stale, graph, {"gfx": get_gfx_runtime()})


@benchmark()
def test_mega_moe_gfx942_capacity(mtpr, routing):
    """Every rank brings ``mtpr`` (the layer's max_tok_per_rank) rows; ``routing``:
    "uniform" or "all_to_one" (every route of every rank to rank 0). At 16384 on 8 ranks
    the receive rows take 3 to 4 GiB (the wide kernels); all_to_one fills past 2 GiB.
    "hybrid main": the hybrid path on main tasks only."""
    rank = _STATE["rank"]
    tokens = (mtpr,) * WORLD
    seed = _STATE["case"] = _STATE.get("case", 0) + 2
    inputs = _make_inputs(tokens, rank, seed, routing, padding=False)
    stale = _make_inputs(tokens, rank, seed + 1, padding=False)
    paths = ["main", "hybrid", "hybrid main", "auto"]
    return _run_paths(tokens, paths, inputs, stale, False, {"gfx": get_gfx_runtime()})


# Rows one expert of the first and of the last rank receive in test_hybrid_tails: around
# 128, the main tasks' 96 and 112-row variants, host.HYBRID_TAIL_MIN (below 256 rows 160
# on MI300X, 192 on MI308X; past them 128 on MI300X, 192 on MI308X) and 256 and
# multiples of 256 past them.
HYBRID_ROWS = (1, 64, 96, 97, 112, 113, 127, 128, 129, 160, 161, 192, 193, 200, 255)
HYBRID_ROWS += (256, 257, 300, 384, 385, 416, 417, 448, 449, 511, 512, 513, 700)


def test_hybrid_tails():
    """The hybrid path around its split of an expert's rows into 256-row large_M
    tasks and 128-row main tasks: experts k of the first and of the last rank receive
    HYBRID_ROWS[k] rows each, from every rank (rank r sends 1/WORLD of them, the first
    ranks one more), eagerly and as a CUDA graph; main tasks only ("hybrid main"), and
    the main path on the same rows."""
    rank = _STATE["rank"]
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
    x, wts, _ = _make_inputs(tokens, rank, seed, padding=False)
    stale = _make_inputs(tokens, rank, seed + 1, padding=False)
    paths = ["main", "hybrid", "hybrid pq", "hybrid main"]
    for graph in (False, True):
        _run_paths(tokens, paths, (x, wts, ids), stale, graph, {})


def _layer(rank, weights, mtpr, small_mtpr=SMALL_MTPR, policy=True, large_m=True):
    """``small_mtpr``: small_M's tokens per rank (0: none); ``policy``: the RoutePolicy
    the instance picks paths with (True: the test's; None: its layer's measured one);
    ``large_m``: large_m_enabled (False: no hybrid path). a8w8_ptpc and ``--norm``
    have no small_M."""
    from aiter.ops.flydsl.kernels.mega_moe_gfx942 import MegaMoEGfx942, RoutePolicy

    if policy is True:
        # hybrid_main_pct 1: every call with counts runs main tasks only (the main path;
        # route="hybrid": the hybrid kernel's main tasks)
        policy = RoutePolicy(small_max=SMALL_MTPR, hybrid_main_pct=1)
    w1, w1_scale, w2, w2_scale = weights
    quant = _STATE["quant"]
    if quant != "a8w4" or _STATE.get("norm") is not None:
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
        quant=quant,
        small_m_mtprs=(small_mtpr,),
        large_m_enabled=large_m,
        route_policy=policy,
        x_quant=_STATE.get("x_quant", "per_1x128"),
        post_gemm2_rmsnorm=_STATE.get("norm") is not None,
        post_gemm2_rms_zero_centered=True,
    )
    mega.bind_weights(w1, w1_scale, w2, w2_scale)
    _STATE["beat"] = time.monotonic()
    return mega


def test_nan_rows_in_partial_large_task():
    """NaN rows must not reach the other rows of their block. Ranks 0, 1 and 2 send
    rows - 80, 48 and 32 tokens to each of experts 0 .. k-1, and every row of rank 0
    holds a NaN. Each of these experts then receives 16 rows past the hybrid path's
    tail_min below 256 rows (host.HYBRID_TAIL_MIN; 176 on MI300X, 208 on MI308X): one
    large_M task whose last 64-row stage is partial. With unequal sources the rows
    interleave until the smaller ones run out, so the task's last rows are rank 0's.
    large_M's tail retirement used to add a later stage's last partial (NaN rows), times
    a scale of 0, to rows of the first."""
    from aiter.ops.flydsl.kernels.mega_moe_gfx942 import host
    from aiter.ops.flydsl.kernels.mega_moe_gfx942.mega_moe import device_cus

    rank = _STATE["rank"]
    rows = host.HYBRID_TAIL_MIN[device_cus()][0] + 16
    tokens = (rows - 80, 48, 32) + (0,) * (WORLD - 3)
    seed = _STATE["case"] = _STATE.get("case", 0) + 2
    x, wts, _ = _make_inputs(tokens, rank, seed, padding=False)
    ids = torch.arange(TOPK, device="cuda").repeat(tokens[rank], 1)
    if rank == 0:
        x[:, 5] = float("nan")
    stale = _make_inputs(tokens, rank, seed + 1, padding=False)
    paths = ["main", "main pq", "hybrid", "hybrid pq", "small"]
    _run_paths(tokens, paths, (x, wts, ids), stale, False, {})


def test_small_m_below_one_m_tile(weights):
    """small_m_mtprs=(1,): 8 rows of fixed slots per expert, less than one m-tile of
    the small kernel (64 rows), round up to the m-tile. One token per rank. The
    instance is built with large_m_enabled=False: it holds no hybrid path, runs calls
    without counts on main and refuses the hybrid path."""
    rank = _STATE["rank"]
    mega = _layer(rank, weights, 1, small_mtpr=1, large_m=False)
    assert not mega.large_m_available and not mega.route_policy.hybrid
    assert mega.route() == "main" and mega.route([1] * WORLD) == "small_M"
    tokens = (1,) * WORLD
    seed = _STATE["case"] = _STATE.get("case", 0) + 2
    inputs = _make_inputs(tokens, rank, seed)
    stale = _make_inputs(tokens, rank, seed + 1, padding=False)
    _run_paths(tokens, ["small"], inputs, stale, False, {}, layers={"full": mega})
    try:
        mega.forward(*inputs, route="hybrid")
    except ValueError:
        pass
    else:
        raise AssertionError("large_m_enabled=False: the hybrid path ran")


def test_small_m_tiny_boundary():
    """small_M around its small-batch kernel's bound, ``small_m.SMALL_TINY_ROWS`` rows on
    the busiest rank (the BM 16 kernel MI308X's decode steps run): the busiest rank at
    the bound and one row past it, with padding rows, invalid slots and a NaN row, and
    every rank at the bound with every route to rank 0's first top-k experts (each then
    gets every routed row, many m-tiles), eagerly and as a CUDA graph, on small_M and
    on the path every rank's rows pick."""
    from aiter.ops.flydsl.kernels.mega_moe_gfx942.small_m import SMALL_TINY_ROWS

    rank = _STATE["rank"]
    for busiest, to_one in (
        (SMALL_TINY_ROWS, False),
        (SMALL_TINY_ROWS + 1, False),
        (SMALL_TINY_ROWS, True),
    ):
        tokens = (
            (busiest,) * WORLD
            if to_one
            else tuple(min(n, busiest) for n in WORLD_TOKENS[WORLD][0])
        )
        seed = _STATE["case"] = _STATE.get("case", 0) + 2
        x, wts, ids = _make_inputs(tokens, rank, seed)
        if to_one:
            valid = (ids >= 0) & (ids < E)
            ids = torch.where(valid, torch.arange(TOPK, device=ids.device), ids)
        stale = _make_inputs(tokens, rank, seed + 1, padding=False)
        for graph in (False, True):
            _run_paths(tokens, ["small", "auto"], (x, wts, ids), stale, graph, {})


def _scaled_weights(weights, w1_gain, w2_gain):
    """``weights`` (prepare_weights' output) with w1 and w2 scaled by 2^w1_gain and
    2^w2_gain through the per-channel exponents at the tail of the fd2 scales
    (a8w8_ptpc: its per-channel scales)."""
    w1, w1_scale, w2, w2_scale = weights
    scales = []
    for w, scale, gain in ((w1, w1_scale, w1_gain), (w2, w2_scale, w2_gain)):
        scale = scale.clone()
        if _STATE["quant"] != "a8w4":
            scales.append(scale.mul_(2.0**gain))
            continue
        tail = w.shape[0] * w.shape[1] * 4
        scale.view(torch.uint8)[-tail:].view(torch.int32).add_(gain)
        scales.append(scale)
    return w1, scales[0], w2, scales[1]


def test_tiny_activations(weights):
    """Activations far below 1, whose 128-column groups have an amax below 2^-120.1
    (where the FP8 factor 240 / amax overflows FP32), with the weights scaled the other
    way so that the output is ordinary: gemm1 outputs of about 2^-121 (w1 2^64 times
    smaller, w2 2^120 times larger) on every path, and x 2^123 times smaller (w1 2^123
    times larger) on the paths whose x quant is this layer's (main and small_M; the
    ``pq`` paths take aiter's per_1x128 or per_Token quant). Then x 2^105 times smaller
    and w1 2^122 times larger on rows routed to the first experts, whose many rows the
    hybrid path runs as large_M tasks: GEMM1's accumulators times the channel factors
    (about 2^115) alone pass FP32's range, the scaled outputs (about 2^21) do not, so
    an epilogue must apply the x scales with them, not after them. There x is +-1 or
    +-1/2 times 2^-105, which both x quants take to FP8 exactly: past the clamp, an
    output whose sign FP8 rounding flipped would jump."""
    rank, layers = _STATE["rank"], _STATE["layers"]
    few = WORLD_TOKENS[WORLD][0]
    every = ["main", "main pq", "hybrid", "hybrid pq", "small"]
    first = (SMALL_MTPR,) * WORLD
    cases = (
        (0, -64, 120, every, few, "uniform", False),
        (-123, 123, 0, ["main", "small"], few, "uniform", False),
        (-105, 122, 0, ["main", "hybrid"], first, "first_experts", True),
    )
    for x_gain, w1_gain, w2_gain, paths, tokens, routing, exact in cases:
        scaled = _scaled_weights(weights, w1_gain, w2_gain)
        for mega in layers.values():
            mega.bind_weights(*scaled)
        seed = _STATE["case"] = _STATE.get("case", 0) + 2
        x, wts, ids = _make_inputs(tokens, rank, seed, routing)
        stale = list(_make_inputs(tokens, rank, seed + 1, padding=False))
        if exact:
            # the NaN row stays NaN
            x = (torch.sign(x) * torch.where(x.abs() < 0.67, 0.5, 1.0)).to(x.dtype)
        x, stale[0] = x * 2.0**x_gain, stale[0] * 2.0**x_gain
        gains = (w1_gain, w2_gain)
        _run_paths(tokens, paths, (x, wts, ids), stale, False, {}, gains=gains)
    for mega in layers.values():
        mega.bind_weights(*weights)


def test_outlier_channels(weights):
    """Rows with outlier channels on every path, by the layers' x quant: an outlier sets
    the scale of its 128-column group per 1x128, of its row per token. SMALL_MTPR rows
    per rank, routed to the first experts of every rank ("first_experts": the hybrid
    path runs large_M tasks too). OUTLIER_COLS times 2^6 in every row, which also sets
    the rows' scales an order of magnitude apart: within ATOL either way (FP8 keeps
    each value's relative precision down to about 2^-15 of its scale's amax). The same
    columns at +-2^16 with w1 zero there (they add nothing to the output): per token
    every other value of the row then falls into FP8's subnormals, per 1x128 only those
    of the outliers' groups; within OUTLIER_ATOL of the x quant."""
    from aiter.ops.flydsl.kernels.mega_moe_gfx942 import MegaMoEGfx942

    rank, mega = _STATE["rank"], _STATE["layers"]["full"]
    tokens = (SMALL_MTPR,) * WORLD
    cols = [c % H for c in OUTLIER_COLS]
    paths = ["main", "main pq", "hybrid", "hybrid pq", "small"]
    seed = _STATE["case"] = _STATE.get("case", 0) + 2
    x, wts, ids = _make_inputs(tokens, rank, seed, "first_experts")
    stale = _make_inputs(tokens, rank, seed + 1, padding=False)
    big = x.clone()
    big[:, cols] *= 2**6
    _run_paths(tokens, paths, (big, wts, ids), stale, False, {})
    zeroed, ref_weights = _make_weights(rank, zero_cols=cols)
    mega.bind_weights(*MegaMoEGfx942.prepare_weights(*zeroed, quant=mega.quant))
    huge = x.clone()
    huge[:, cols] = torch.where(x[:, cols] < 0, -(2.0**16), 2.0**16).to(x.dtype)
    try:
        _run_paths(
            tokens,
            paths,
            (huge, wts, ids),
            stale,
            False,
            {},
            ref_weights=ref_weights,
            atol=OUTLIER_ATOL[mega.x_quant],
        )
    finally:
        mega.bind_weights(*weights)


def test_capacity_checked_before_allocation(weights):
    """A capacity whose buffers the kernels cannot address is refused before the first
    symmetric allocation: small_M at 2048 tokens per rank (its fixed slots, WORLD x 2048
    rows per local expert, reach 2 GiB), and max_tok_per_rank 32768 (more routes than
    the plan kernels' slices hold), on 8 ranks as on 4."""
    import mori.shmem as ms

    rank = _STATE["rank"]
    small = 2048
    cases = {
        f"small_m_mtprs=({small},)": {"mtpr": MTPR, "small_mtpr": small},
        "max_tok_per_rank=32768": {"mtpr": 32768, "small_mtpr": 0},
    }
    if _STATE["quant"] != "a8w4" or _STATE.get("norm") is not None:  # no small_M
        del cases[f"small_m_mtprs=({small},)"]
    created, create = [], ms.mori_shmem_create_tensor
    ms.mori_shmem_create_tensor = lambda *a: created.append(a) or create(*a)
    try:
        for name, kwargs in cases.items():
            try:
                _layer(rank, weights, **kwargs)
            except ValueError:
                continue
            raise AssertionError(f"{name}: no ValueError")
    finally:
        ms.mori_shmem_create_tensor = create
    assert not created, f"{len(created)} symmetric tensors allocated before refusing"


def test_input_checks():
    """Calls the layer refuses before it launches anything: one row more than
    max_tok_per_rank on forward / forward_prequant, x of another width on every call
    or of another dtype on forward_small_m, a current device other than the layer's
    (the kernels launch on the current device's stream), counts that are not every
    rank's or fewer than this rank's rows, and a path the call does not take or that
    does not exist; weights bound as another tensor at a bound address (a reshaped
    view: checked again, not taken from the cache) and MegaMoEV2's bound-weight
    attributes assigned. Then MegaMoEV2's call forms run: a raw stream handle and
    forward_prequant's mask_invalid_slots."""
    mega = _STATE["layers"]["full"]
    n = MTPR + 1
    ids = torch.zeros((n, TOPK), dtype=torch.int32, device="cuda")
    wts = torch.zeros((n, TOPK), dtype=torch.float32, device="cuda")
    x = torch.zeros((n, H), dtype=dtypes.bf16, device="cuda")
    x_q = x.to(dtypes.fp8)
    groups = 1 if mega.x_quant == "per_token" else H // 128
    x_scale = torch.ones((n, groups), dtype=torch.float32, device="cuda")
    small = {"max_tokens": SMALL_MTPR}
    other = (torch.cuda.current_device() + 1) % torch.cuda.device_count()
    bound = (mega._s1_w1, mega._s1_w1_scale, mega.w2, mega.w2_scale)

    def elsewhere(call):
        with torch.cuda.device(other):
            return call()

    cases = {
        "forward past max_tok_per_rank": (
            ValueError,
            lambda: mega.forward(x, wts, ids),
        ),
        "forward_prequant past max_tok_per_rank": (
            ValueError,
            lambda: mega.forward_prequant(x_q, x_scale, wts, ids),
        ),
        "forward_small_m with x of half width": (
            ValueError,
            lambda: mega.forward_small_m(x[:1, : H // 2], wts[:1], ids[:1], **small),
        ),
        "forward with x of half width": (
            ValueError,
            lambda: mega.forward(x[:1, : H // 2], wts[:1], ids[:1]),
        ),
        "forward_prequant with x of half width": (
            ValueError,
            lambda: mega.forward_prequant(
                x_q[:1, : H // 2], x_scale[:1, : H // 256], wts[:1], ids[:1]
            ),
        ),
        "forward_small_m with f32 x": (
            TypeError,
            lambda: mega.forward_small_m(x[:1].float(), wts[:1], ids[:1], **small),
        ),
        "forward with another current device": (
            ValueError,
            lambda: elsewhere(lambda: mega.forward(x[:1], wts[:1], ids[:1])),
        ),
        "forward_small_m with another current device": (
            ValueError,
            lambda: elsewhere(
                lambda: mega.forward_small_m(x[:1], wts[:1], ids[:1], **small)
            ),
        ),
        "forward with counts of one rank too few": (
            ValueError,
            lambda: mega.forward(x[:1], wts[:1], ids[:1], counts=(1,) * (WORLD - 1)),
        ),
        "forward with more rows than the counts": (
            ValueError,
            lambda: mega.forward(x[:2], wts[:2], ids[:2], counts=(1,) * WORLD),
        ),
        "forward_prequant on small_M": (
            ValueError,
            lambda: mega.forward_prequant(
                x_q[:1], x_scale[:1], wts[:1], ids[:1], route="small_M"
            ),
        ),
        "forward on large_M, no path any more": (
            ValueError,
            lambda: mega.forward(x[:1], wts[:1], ids[:1], route="large_M"),
        ),
        "forward on a path that does not exist": (
            ValueError,
            lambda: mega.forward(x[:1], wts[:1], ids[:1], route="medium_M"),
        ),
        "bind_weights with a reshaped view of the bound w1": (
            ValueError,
            lambda: mega.bind_weights(mega._s1_w1.view(-1), *bound[1:]),
        ),
        "assigning MegaMoEV2's _s1_w1": (
            AttributeError,
            lambda: setattr(mega, "_s1_w1", bound[0]),
        ),
    }
    for name, (error, call) in cases.items():
        try:
            call()
        except error:
            continue
        raise AssertionError(f"{name}: no {error.__name__}")
    assert mega._s1_w1 is bound[0], "a refused binding replaced the bound w1"
    raw = torch.cuda.current_stream().cuda_stream
    mega.forward(x[:1], wts[:1], ids[:1], stream=raw)
    mega.forward_prequant(
        x_q[:1], x_scale[:1], wts[:1], ids[:1], mask_invalid_slots=True
    )
    torch.cuda.synchronize()


def test_post_norm_checks():
    """A layer with post_gemm2_rmsnorm refuses a call without its norm weight or with
    one of another width or dtype, and a layer with small_M."""
    mega = _STATE["layers"]["full"]
    x = torch.zeros((1, H), dtype=dtypes.bf16, device="cuda")
    ids = torch.zeros((1, TOPK), dtype=torch.int32, device="cuda")
    wts = torch.zeros((1, TOPK), dtype=torch.float32, device="cuda")
    gain = _STATE["norm"]
    for name, weight in {
        "no weight": None,
        "half the width": gain[: H // 2],
        "an f32 weight": gain.float(),
    }.items():
        try:
            mega.forward(x, wts, ids, post_gemm2_rms_weight=weight)
        except ValueError:
            continue
        raise AssertionError(f"post_gemm2_rmsnorm with {name}: no ValueError")
    from aiter.ops.flydsl.kernels.mega_moe_gfx942 import MegaMoEGfx942

    W = mega._W
    try:
        MegaMoEGfx942(
            rank=_STATE["rank"],
            world_size=WORLD,
            model_dim=H,
            inter_dim=I,
            experts=E,
            topk=TOPK,
            w1=W["w1"],
            w1_scale=W["w1_scale"],
            w2=W["w2"],
            w2_scale=W["w2_scale"],
            max_tok_per_rank=MTPR,
            act=ACT,
            quant=_STATE["quant"],
            small_m_mtprs=(SMALL_MTPR,),
            post_gemm2_rmsnorm=True,
        )
    except ValueError:
        return
    raise AssertionError("post_gemm2_rmsnorm with small_M: no ValueError")


def test_routes():
    """RoutePolicy picks small_M up to small_max rows on the busiest rank (within
    small_M's capacity), the hybrid path above (with ``hybrid``; else the main path),
    except the main path from ``hybrid_main_pct`` percent of the rows on the busiest
    rank or up to ``hybrid_main_max`` rows there (main tasks only); a rank without rows
    counts its padding row; it takes every threshold but small_max by keyword only. An
    instance picks no small_M for forward_prequant, runs the hybrid path without counts
    (main where the policy has no hybrid), refuses counts that are not one per rank
    within max_tok_per_rank, and takes its layer's measured policy, the nearest one's
    (other experts per rank) or its device's default."""
    import dataclasses

    from aiter.ops.flydsl.kernels.mega_moe_gfx942 import routes
    from aiter.ops.flydsl.kernels.mega_moe_gfx942.mega_moe import device_cus

    small, main, hybrid = routes.SMALL_M, routes.MAIN, routes.HYBRID
    policy = routes.RoutePolicy(small_max=128)
    no_hybrid = dataclasses.replace(policy, hybrid=False)
    idle = [0] * (WORLD - 1)
    picks = [
        (policy, [1] * WORLD, {"small_rows": 128}, small),
        (policy, [128] + idle, {"small_rows": 128}, small),
        (policy, [128] + idle, {"small_rows": 64}, hybrid),
        (policy, [129] + idle, {"small_rows": 128}, hybrid),
        (policy, [0] * WORLD, {}, hybrid),
        (no_hybrid, [1] * WORLD, {"small_rows": 128}, small),
        (no_hybrid, [129] + idle, {"small_rows": 128}, main),
    ]
    for pol, counts, kwargs, want in picks:
        got = pol.pick(counts, **kwargs)
        assert got == want, f"{pol} {counts} {kwargs}: picked {got}, expected {want}"
    try:
        routes.RoutePolicy(128, False)
    except TypeError:
        pass
    else:
        raise AssertionError("RoutePolicy took a threshold past small_max by position")
    # hybrid_main_pct / hybrid_main_max: main tasks only from that share of the rows on
    # the busiest rank, or up to that many rows there
    share = dataclasses.replace(policy, hybrid_main_pct=75)
    few = dataclasses.replace(policy, hybrid_main_max=448)
    rest = WORLD - 1
    for pol, counts, want in (
        (share, [3000] + idle, True),
        (share, [3 * rest] + [1] * rest, True),
        (share, [3 * rest - 1] + [1] * rest, False),
        (share, [1000] * WORLD, False),
        (policy, [3000] + idle, False),
        (few, [448] * WORLD, True),
        (few, [449] + [448] * rest, False),
        (few, [0] * WORLD, True),
    ):
        got = pol.hybrid_main_only(counts)
        assert got == want, f"{pol} {counts}: main tasks only {got}, expected {want}"
        # those calls run on the main path itself
        got = pol.pick(counts)
        assert got == (main if want else hybrid), f"{pol} {counts}: picked {got}"

    mega, second = _STATE["layers"]["full"], _STATE["layers"]["measured"]
    # the test's policy: every call with counts on main tasks only
    assert mega.route() == hybrid
    assert mega.route([SMALL_MTPR] + idle) == small
    assert mega.route([SMALL_MTPR] + idle, prequant=True) == main
    assert mega.route([MTPR] * WORLD) == main and mega.route(max_tokens=MTPR) == main
    kept = mega.route_policy
    mega.route_policy = dataclasses.replace(kept, hybrid_main_pct=0)
    try:
        assert mega.route([SMALL_MTPR] + idle) == small
        assert mega.route([SMALL_MTPR] + idle, prequant=True) == hybrid
        assert mega.route([MTPR] + idle) == hybrid
        mega.route_policy = dataclasses.replace(kept, hybrid=False)
        assert mega.route() == main and mega.route([MTPR] + idle) == main
    finally:
        mega.route_policy = kept
    assert mega.large_m_available and mega.route() == hybrid
    for counts, kwargs in (
        ([1] * (WORLD - 1), {}),
        ([-1] + idle, {}),
        ([MTPR + 1] + idle, {}),
        ([1] * WORLD, {"max_tokens": 1}),
    ):
        try:
            mega.route(counts, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"route({counts}, {kwargs}): no ValueError")

    layer = {"model_dim": 5120, "inter_dim": 2304, "topk": 6}
    measured = routes.policy_for(cus=80, world_size=4, experts=384, **layer)
    assert measured is routes._TUNED[(80, 4, 5120, 2304, 96, 6)]
    assert routes.policy_for(cus=80, world_size=4, experts=388, **layer) is measured
    assert routes.policy_for(cus=80, world_size=8, experts=384, **layer) is (
        routes._DEFAULT[80]
    )
    assert routes.policy_for(cus=1, world_size=4, experts=384, **layer) == (
        routes.RoutePolicy()
    )
    shape = {"model_dim": H, "inter_dim": I, "topk": TOPK}
    assert second.route_policy == routes.policy_for(
        cus=device_cus(), world_size=WORLD, experts=E, **shape
    )


def test_eligible_bounds():
    """eligible() takes a layer's routed experts plus up to half as many redundant
    ones, as long as the ranks divide them, and refuses more, a count the ranks do not
    divide, fewer than the routed experts, another top-k and another activation."""
    from aiter.ops.flydsl.kernels.mega_moe_gfx942 import eligible

    routed = MODELS[_STATE["model"]][2]
    most = (routed + routed // 2) // WORLD * WORLD
    shape = {"world_size": WORLD, "model_dim": H, "inter_dim": I, "topk": TOPK}
    takes = {"routed": routed, "routed + half": most}
    refuses = {
        "past routed + half": {"experts": most + WORLD},
        "not a multiple of the ranks": {"experts": routed + 1},
        "fewer than routed": {"experts": routed - WORLD},
        "another top-k": {"experts": routed, "topk": TOPK + 1},
        "another activation": {"experts": routed, "act": "gelu"},
    }
    shape["quant"] = _STATE["quant"]
    for name, experts in takes.items():
        assert eligible(**shape, experts=experts), f"{name}: refused"
    for name, kwargs in refuses.items():
        assert not eligible(**{**shape, **kwargs}), f"{name}: taken"
    assert not eligible(**{**shape, "experts": routed, "quant": "a8w8"})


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
        if args.norm:
            gen = torch.Generator(device="cuda").manual_seed(7)
            gain = torch.randn(H, device="cuda", generator=gen).mul_(0.1)
            _STATE["norm"] = gain.to(dtypes.bf16)
        small = args.quant == "a8w4" and not args.norm
        test_prepare_weights_checks()
        test_prepare_weights_ptpc_checks()
        weights, ref_weights = _make_weights(rank)
        weights = MegaMoEGfx942.prepare_weights(*weights, quant=args.quant)
        _STATE.update(
            rank=rank, ref_weights=ref_weights, model=args.model, x_quant=args.x_quant
        )
        _STATE["layers"] = {
            "full": _layer(rank, weights, MTPR),
            "measured": _layer(rank, weights, MTPR, policy=None),
        }
        # small_M (route picks, its input checks) runs a8w4 without the norm only
        if small:
            test_routes()
        test_eligible_bounds()
        if small:
            test_input_checks()
        if args.norm:
            test_post_norm_checks()
        test_nan_rows_in_partial_large_task()
        test_hybrid_tails()
        if small:
            test_small_m_below_one_m_tile(weights)
            test_small_m_tiny_boundary()
        test_tiny_activations(weights)
        test_outlier_channels(weights)
        test_capacity_checked_before_allocation(weights)
        rows = [
            test_mega_moe_gfx942(tokens, graph)
            for tokens, graph in itertools.product(args.tokens, args.graph)
        ]
        title = (
            f"MegaMoEGfx942 {args.quant} {args.model}"
            + (f" +{args.redundant} experts" if args.redundant else "")
            + (", x quantized per token" if args.x_quant == "per_token" else "")
            + (", post-GEMM2 RMSNorm" if args.norm else "")
        )
        _summary(f"{title}, max_tok_per_rank {MTPR}", rows, rank)
        rows = []
        for mtpr in args.mtpr:
            # the main and hybrid paths on one instance's buffers, no small_M
            _STATE["layers"] = {"full": _layer(rank, weights, mtpr, small_mtpr=0)}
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
        default=None,
        help="max_tok_per_rank of the full-capacity layers (default: 2048 and the "
        "largest, 16384)",
    )
    parser.add_argument(
        "-r",
        "--routing",
        nargs="*",
        choices=["uniform", "all_to_one"],
        default=["uniform", "all_to_one"],
        help="routing of the full-capacity calls",
    )
    parser.add_argument(
        "--x-quant",
        nargs="*",
        choices=["per_1x128", "per_token"],
        default=["per_1x128", "per_token"],
        help="the layers' x (GEMM1 activation) FP8 quant: per 1x128 or per token",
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
    # 16384: the plan kernels' limit. There the receive rows pass 2 GiB (the wide
    # kernels) on 8 ranks, and on 4 at top-8.
    args.mtpr = args.mtpr or [2048, 16384]
    # one spawn of WORLD ranks per configuration
    sweep = itertools.product(
        args.world, args.model, args.redundant, args.x_quant, args.quant
    )
    for world, model, redundant, x_quant, quant in sweep:
        run = argparse.Namespace(**vars(args))
        run.world, run.model, run.redundant = world, model, redundant
        run.x_quant, run.quant = x_quant, quant
        _use_model(model, world, redundant)
        if redundant < 0 or E % WORLD:
            parser.error(f"--redundant {redundant}: {E} experts over {WORLD} ranks")
        run.tokens = args.tokens or WORLD_TOKENS[WORLD]
        for tokens in run.tokens:
            ok = isinstance(tokens, tuple) and len(tokens) == WORLD
            if not ok or max(tokens) > MTPR:
                parser.error(f"--tokens takes {WORLD} counts <= {MTPR}, got {tokens}")
        reason = _skip_reason(model, quant)
        if reason:
            aiter.logger.warning(
                "test_mega_moe_gfx942 %s %s EP%d +%d %s skipped: %s",
                quant,
                model,
                world,
                redundant,
                x_quant,
                reason,
            )
            continue
        mp.spawn(_worker, args=(_free_port(), run), nprocs=WORLD, join=True)


if __name__ == "__main__":
    main()
