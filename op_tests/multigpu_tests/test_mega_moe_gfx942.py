# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""MegaMoEGfx942 (the gfx942 EP4 / EP8 a8w4 / a8w8 MegaMoE) accuracy and performance on 8
(or, with ``--world 4``, 4) GPUs.

The layer is DeepSeek-V4-Flash's MoE: H 4096, I 2048, 256 experts (32 per rank, 64 on 4
ranks), top-6, silu with swiglu_limit 10. Every output is checked against an fp32 reference
with the clamp. The test's instance with large_M also holds the main path, on the same
buffers (``set_large_m_enabled`` picks one per call), and small_M (the small kernel for
a8w4, the main path at the small-input capacity for a8w8): each case runs the paths in
turn on it, so every path starts on buffers another one wrote. "alone" is the main path
of an instance built without large_M.
``--quant a8w8`` runs the layer on FP8 128x128 block-scale experts instead of MXFP4
ones; some of their blocks have scale 0 over non-zero bytes (they must contribute
nothing).
``--model`` takes another model's MoE layer over the ranks (``MODELS``):
DeepSeek-V4.1-Flash (H 5120, I 2304, 384 experts, top-6, silu with swiglu_limit 10) or
MiMo-V2.6-Flash (H 4096, I 2048, 256 experts, top-8, silu). A layer that ``eligible()``
does not take is skipped.
``--redundant R`` adds R experts to the layer, as redundant copies of experts do
(sglang's ``--ep-num-redundant-experts``): more experts per rank (e.g. 49 on
DeepSeek-V4.1-Flash's EP8 with R 8), routed like the others.

- test_mega_moe_gfx942: every path (main and large_M, each also on x quantized
  beforehand by aiter's per_1x128 quant ("main pq", "large pq", timed with that quant),
  and small_M) eagerly and as a CUDA graph replay, and "auto" / "auto pq": the path
  that every rank's rows pick (``forward(..., counts=)``; the test's instance picks
  small_M up to SMALL_MTPR rows on the busiest rank, the main path up to MAIN_MAX,
  large_M above). The ranks hold different token
  counts, one rank holds none, and some rows are padding (every id == experts, as
  sglang marks them, or -1) or have invalid slots (-1, experts, +-2^32: the ids are
  int64, torch.topk's dtype). One row's x holds a NaN: its output must not be finite,
  except on large_M's ``forward``, whose x quant (aiter's per_1x128) drops a NaN.
- test_mega_moe_gfx942_capacity: every rank brings max_tok_per_rank rows. With
  "all_to_one" routing every route of every rank goes to rank 0, which must receive
  all of them (WORLD x the uniform average). At max_tok_per_rank 16384 on 8 ranks its
  receive rows take 3 to 4 GiB (the kernels' wide addressing), and all_to_one fills them
  past 2 GiB (on MiMo-V2.6-Flash's top-8, past 4 GiB); on 4 ranks they take 1.5 to 2
  GiB (wide at top-8).
- test_nan_rows_in_two_stage_block: NaN rows in a block of 128 rows must not reach its
  finite rows (large_M's stages of 64 rows).
- test_small_m_below_one_m_tile: small_M with ``small_m_mtprs=(1,)``, fewer fixed slots
  than one m-tile.
- test_small_m_tiny_boundary: small_M with the busiest rank at the small-batch kernel's
  bound (``small_m.SMALL_TINY_ROWS``, the BM 16 kernel on MI308X) and one row past it,
  and with every route to a few experts of rank 0 (many m-tiles each), eagerly and as
  a CUDA graph.
- test_tiny_activations: activations whose 128-column groups have an amax below
  2^-120.1, where the FP8 factor 240 / amax overflows FP32, with the weights scaled the
  other way so that the output is ordinary.
- test_capacity_checked_before_allocation: a capacity whose buffers the kernels cannot
  address is refused before any symmetric allocation.
- test_routes: the paths RoutePolicy picks from every rank's rows, the paths an instance
  holds and the counts it refuses, and the measured policy a layer takes.
- test_eligible_bounds: the expert counts, top-k and activation ``eligible()`` takes.

The test spawns its 8 processes (``--world 4``: 4, on GPUs 0-3 of HIP_VISIBLE_DEVICES),
once per configuration: ``--world``, ``--quant``, ``--model`` and ``--redundant`` each
take a list.

    python3 op_tests/multigpu_tests/test_mega_moe_gfx942.py
    HIP_VISIBLE_DEVICES=2,3,4,5 python3 op_tests/multigpu_tests/test_mega_moe_gfx942.py \\
        --world 4 --model DeepSeek-V4.1-Flash
    python3 op_tests/multigpu_tests/test_mega_moe_gfx942.py -q a8w4 a8w8 \\
        --model DeepSeek-V4-Flash MiMo-V2.6-Flash DeepSeek-V4.1-Flash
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
from aiter.ops.shuffle import (
    shuffle_scale_a16w4,
    shuffle_weight,
    shuffle_weight_a16w4,
)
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
}
H, I, E, TOPK, ACT, SWIGLU_LIMIT = MODELS["DeepSeek-V4-Flash"]
E_LOCAL = E // WORLD
# Not a power of two: max_tok_per_rank is a hard limit below the capacity (1024).
MTPR, SMALL_MTPR = 1000, 128
# The busiest rank's rows up to which the test's instance picks the main path (above
# SMALL_MTPR): the default cases pick small_M and the main path, the full-capacity ones
# large_M.
MAIN_MAX = 999
# Bound on |out - ref| / rms(reference row) over every element of a routed row. The
# kernels quantize x and the gemm1 output to fp8 e4m3 (3 mantissa bits): the largest
# error measured over all cases is 0.31 (8 x 8192 tokens to one rank).
ATOL = 0.5
# A rank whose case makes no progress for this long fails the test: the kernels spin on
# their peers, so a protocol bug hangs every rank instead of raising. The window restarts
# when a layer is built, when a case starts (before its reference) and after each path.
HANG_S = 300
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


def _skip_reason(quant, model="DeepSeek-V4-Flash"):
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
    if not eligible(**shape, quant=quant, act=ACT):
        return f"MegaMoEGfx942 ({quant}) does not run {model}'s layer on this device"
    return None


def _make_weights(rank, quant):
    """This rank's experts in the form the layer takes and the fp32 dequantized
    weights for the reference."""
    if quant == "a8w8":
        return _make_weights_a8w8(rank)
    return _make_weights_a8w4(rank)


def _make_weights_a8w8(rank):
    """FP8 128x128 block-scale experts in aiter's fp8 MoE preshuffle
    (``shuffle_weight(w, (16, 16))``, as sglang loads them for aiter). About 3% of the
    blocks have scale 0 over non-zero bytes, which must contribute nothing."""
    gen = torch.Generator(device="cuda").manual_seed(1000 + rank)
    fp8_max = torch.finfo(dtypes.fp8).max

    def block_quant(rows, cols, std):
        shape = (E_LOCAL, rows // 128, 128, cols // 128, 128)
        w = torch.randn(shape, device="cuda", generator=gen).mul_(std)
        zero = torch.rand(
            (E_LOCAL, rows // 128, cols // 128), device="cuda", generator=gen
        ).lt(0.03)
        # Expert 0's first 128 rows: a zero-scale block before blocks whose scales
        # (2^-130) are too small for a ratio to a stand-in of 1 for the zero.
        zero[0, 0, 0] = True
        scale = (w.abs().amax(dim=(2, 4)) / fp8_max).masked_fill(zero, 0.0)
        q = (w / scale.clamp_min(1e-30)[:, :, None, :, None]).to(dtypes.fp8)
        del w
        scale[0, 0, 1:] = 2.0**-130
        junk = (torch.rand(shape, device="cuda", generator=gen) * 2 - 1).to(dtypes.fp8)
        q = torch.where(zero[:, :, None, :, None], junk, q)
        ref = q.float() * scale[:, :, None, :, None]
        return q.view(E_LOCAL, rows, cols), scale, ref.view(E_LOCAL, rows, cols)

    w1, w1_scale, w1_ref = block_quant(2 * I, H, H**-0.25)
    w2, w2_scale, w2_ref = block_quant(H, I, I**-0.25)
    kernel = (
        shuffle_weight(w1, layout=(16, 16)).contiguous(),
        w1_scale,
        shuffle_weight(w2, layout=(16, 16)).contiguous(),
        w2_scale,
    )
    return kernel, (w1_ref, w2_ref)


def _make_weights_a8w4(rank):
    """This rank's experts: the standard a16w4 preshuffle (gate_up=False, as sglang
    loads them) and the fp32 dequantized weights for the reference."""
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
    (k = TOPK). ``routing``: "uniform" (top-k of random scores), or "all_to_one" (k of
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
def run_torch(x, wts, ids, tokens, rank, ref_weights, gains=(0, 0)):
    """fp32 reference: this rank's experts on every rank's rows, summed over ranks.
    ``gains``: w1 and w2 scaled by 2^gains[0] and 2^gains[1] (``_scaled_weights``).
    Returns this rank's rows and the number of routes of all ranks."""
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
        out.index_add_(0, rows, down * wts_all[rows, slots, None])
    dist.all_reduce(out)
    start = sum(tokens[:rank])
    routes = int(((ids_all >= 0) & (ids_all < E)).sum())
    return out[start : start + x.shape[0]], routes


def _all_max(value):
    t = torch.tensor([float(value)], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t)


def _check(name, out, ref, routed, propagates_nan=True):
    """-> (mismatch fraction, max |out - ref| / rms(reference row)), worst rank. A row
    whose reference is not finite (its x holds a NaN) is not compared: with
    ``propagates_nan`` it must come out not finite."""
    out = out.float()
    nan_in = ~torch.isfinite(ref).all(dim=-1)
    ok = routed & ~nan_in
    rms = ref[ok].pow(2).mean(dim=-1, keepdim=True).sqrt()
    err = checkAllclose(
        ref[ok] / rms,
        out[ok] / rms,
        rtol=0,
        atol=ATOL,
        msg=f"{name} routed rows: ",
    )
    # Rows without a route must come out as zeros, not as stale values.
    err += checkAllclose(
        torch.zeros_like(out[~routed]),
        out[~routed],
        rtol=0,
        atol=0,
        msg=f"{name} rows without a route: ",
    )
    if propagates_nan:
        finite = torch.isfinite(out[nan_in]).all(dim=-1).float()
        err += checkAllclose(
            torch.zeros_like(finite),
            finite,
            rtol=0,
            atol=0,
            msg=f"{name} rows with a NaN input not finite: ",
        )
    worst = ((out[ok] - ref[ok]) / rms).abs().max() if ok.any() else 0.0
    return _all_max(err), _all_max(worst)


def _perf(tokens, rank, routes):
    """(FLOPs, bytes) per GPU: every route's two GEMMs; the local experts' weights
    (fp4 + e8m0 scales, or fp8 + fp32 128x128 scales), this rank's bf16 rows in and out,
    and the fp8 rows it receives."""
    flops = 2 * routes * 3 * H * I / WORLD
    weight_bytes = 1 + 4 / 128**2 if _STATE["quant"] == "a8w8" else 1 / 2 + 1 / 32
    nbytes = (
        E_LOCAL * 3 * H * I * weight_bytes
        + 2 * tokens[rank] * H * 2
        + routes / WORLD * H
    )
    return flops, nbytes


def _prequant(x):
    """``forward_prequant``'s input: x quantized by aiter's per_1x128 fp8 quant."""
    if not x.shape[0]:
        return x.new_empty(x.shape, dtype=dtypes.fp8), x.new_empty(
            (0, H // 128), dtype=torch.float32
        )
    return aiter.get_torch_quant(aiter.QuantType.per_1x128)(x, quant_dtype=dtypes.fp8)


def _run_paths(tokens, paths, inputs, stale, graph, ret, layers=None, gains=(0, 0)):
    """Run each path on ``inputs`` (after one call on ``stale`` inputs, so a row the call
    does not write keeps a stale value) and check it; fills ``ret``. ``layers``: the
    instances by name ("large": the one with large_M, which runs every path but "alone";
    "alone": one without large_M), the test's by default; ``gains``: the weights'
    (``run_torch``).
    """
    rank = _STATE["rank"]
    layers = layers or _STATE["layers"]
    x, wts, ids = inputs
    _STATE["beat"] = time.monotonic()
    ref, routes = run_torch(x, wts, ids, tokens, rank, _STATE["ref_weights"], gains)
    _STATE["beat"] = time.monotonic()
    routed = ((ids >= 0) & (ids < E)).any(dim=-1)
    flops, nbytes = _perf(tokens, rank, routes)
    for path in paths:
        mega = layers["alone" if path == "alone" else "large"]
        prequant = path.endswith(" pq")
        if path.startswith("auto") and mega.large_m_available:
            # large_M back among the paths that the rows may pick
            mega.set_large_m_enabled(True)
        route = mega.route(tokens, prequant=prequant) if path.startswith("auto") else ""

        def call(x, wts, ids, path=path, mega=mega, prequant=prequant):
            if path == "small":
                return mega.forward_small_m(x, wts, ids, max_tokens=max(tokens))
            if path.startswith("auto"):
                if prequant:
                    return mega.forward_prequant(*_prequant(x), wts, ids, counts=tokens)
                return mega.forward(x, wts, ids, counts=tokens)
            if mega.large_m_available:
                # large_M or the main path on its buffers, for this call on
                mega.set_large_m_enabled(path.startswith("large"))
            if prequant:
                return mega.forward_prequant(*_prequant(x), wts, ids)
            return mega.forward(x, wts, ids)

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
        # large_M's forward quantizes x with aiter's per_1x128 quant, which drops a NaN.
        drops_nan = path == "large" or (path == "auto" and route == "large_M")
        err, worst = _check(name, out, ref, routed, propagates_nan=not drops_nan)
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
            f"(atol {ATOL})"
        )
        if path.startswith("auto"):
            want = _expected_route(tokens, layers["large"], path.endswith(" pq"))
            got = ret[f"{path} route"]
            assert got == want, f"{path} {tokens}: picked {got}, expected {want}"
    return ret


def _expected_route(tokens, mega, prequant):
    """The path the test's thresholds (SMALL_MTPR, MAIN_MAX) give ``tokens`` on
    ``mega``."""
    busiest = max(max(n, 1) for n in tokens)
    if busiest <= min(SMALL_MTPR, mega.small_m_mtpr) and not prequant:
        return "small_M"
    if busiest <= MAIN_MAX or not mega.large_m_available:
        return "main"
    return "large_M"


@benchmark()
def test_mega_moe_gfx942(tokens, graph):
    """``tokens``: rows per rank (the same tuple on every rank); ``graph``: replay a
    captured CUDA graph instead of eager calls."""
    rank, layers = _STATE["rank"], _STATE["layers"]
    seed = _STATE["case"] = _STATE.get("case", 0) + 2
    inputs = _make_inputs(tokens, rank, seed)
    stale = _make_inputs(tokens, rank, seed + 1, padding=False)
    paths = ["main", "main pq", "large", "large pq"]
    # small_M takes decode batches only.
    if max(tokens) <= layers["large"].small_m_mtpr:
        paths.append("small")
    paths += ["auto", "auto pq", "alone"]
    return _run_paths(tokens, paths, inputs, stale, graph, {"gfx": get_gfx_runtime()})


@benchmark()
def test_mega_moe_gfx942_capacity(mtpr, routing):
    """Every rank brings ``mtpr`` (the layer's max_tok_per_rank) rows; ``routing``:
    "uniform" or "all_to_one" (every route of every rank to rank 0)."""
    rank = _STATE["rank"]
    tokens = (mtpr,) * WORLD
    seed = _STATE["case"] = _STATE.get("case", 0) + 2
    inputs = _make_inputs(tokens, rank, seed, routing, padding=False)
    stale = _make_inputs(tokens, rank, seed + 1, padding=False)
    paths = ["main", "large", "auto"]
    return _run_paths(tokens, paths, inputs, stale, False, {"gfx": get_gfx_runtime()})


def _layer(rank, weights, mtpr, small, large, small_mtpr=SMALL_MTPR, policy=True):
    """``policy``: the instance picks paths with TEST_POLICY (False: with its layer's
    measured policy)."""
    from aiter.ops.flydsl.kernels.mega_moe_gfx942 import MegaMoEGfx942, RoutePolicy

    w1, w1_scale, w2, w2_scale = weights
    mega = MegaMoEGfx942(
        rank=rank,
        world_size=WORLD,
        model_dim=H,
        inter_dim=I,
        experts=E,
        topk=TOPK,
        quant=_STATE["quant"],
        w1=w1,
        w1_scale=w1_scale,
        w2=w2,
        w2_scale=w2_scale,
        max_tok_per_rank=mtpr,
        act=ACT,
        swiglu_limit=SWIGLU_LIMIT,
        small_m_mtprs=(small_mtpr,),
        small_m_enabled=small,
        large_m_enabled=large,
        route_policy=(
            RoutePolicy(small_max=SMALL_MTPR, main_max=MAIN_MAX) if policy else None
        ),
    )
    mega.bind_weights(w1, w1_scale, w2, w2_scale)
    _STATE["beat"] = time.monotonic()
    return mega


def test_nan_rows_in_two_stage_block():
    """NaN rows must not reach the other rows of their block. Ranks 0 and 1 send 96 and
    32 tokens to each of experts 0 .. k-1, and every row of rank 0 holds a NaN. Each of
    these experts then receives 128 rows, two of large_M's four 64-row stages: with
    unequal sources the rows are compacted, so rows 96 .. 127 are rank 0's and the odd
    rows 1 .. 63 rank 1's, whatever order a rank's routes take. large_M's tail
    retirement used to add the second stage's last partial (rows 96 .. 127), times a
    scale of 0, to rows 32 .. 63 of the first."""
    rank = _STATE["rank"]
    tokens = (96, 32) + (0,) * (WORLD - 2)
    seed = _STATE["case"] = _STATE.get("case", 0) + 2
    x, wts, _ = _make_inputs(tokens, rank, seed, padding=False)
    ids = torch.arange(TOPK, device="cuda").repeat(tokens[rank], 1)
    if rank == 0:
        x[:, 5] = float("nan")
    stale = _make_inputs(tokens, rank, seed + 1, padding=False)
    paths = ["main", "main pq", "large", "large pq", "small"]
    _run_paths(tokens, paths, (x, wts, ids), stale, False, {})


def test_small_m_below_one_m_tile(weights):
    """small_m_mtprs=(1,): 8 rows of fixed slots per expert, less than one m-tile of
    the small kernel (64 rows), round up to the m-tile. One token per rank."""
    rank = _STATE["rank"]
    mega = _layer(rank, weights, 1, small=True, large=False, small_mtpr=1)
    tokens = (1,) * WORLD
    seed = _STATE["case"] = _STATE.get("case", 0) + 2
    inputs = _make_inputs(tokens, rank, seed)
    stale = _make_inputs(tokens, rank, seed + 1, padding=False)
    _run_paths(tokens, ["small"], inputs, stale, False, {}, layers={"large": mega})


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
    2^w2_gain through their scales: a8w4 adds the gains to the per-channel exponents at
    the tail of the fd2 scales, a8w8 multiplies the block scales (a block whose scale
    would flush to 0 keeps it: the 2^-130 blocks of ``_make_weights_a8w8``, whose
    contribution is below the reference's resolution either way)."""
    w1, w1_scale, w2, w2_scale = weights
    scales = []
    for w, scale, gain in ((w1, w1_scale, w1_gain), (w2, w2_scale, w2_gain)):
        scale = scale.clone()
        if _STATE["quant"] == "a8w8":
            scaled = scale * 2.0**gain
            scale = torch.where(scaled > 0, scaled, scale)
        else:
            tail = w.shape[0] * w.shape[1] * 4
            scale.view(torch.uint8)[-tail:].view(torch.int32).add_(gain)
        scales.append(scale)
    return w1, scales[0], w2, scales[1]


def test_tiny_activations(weights):
    """Activations far below 1, whose 128-column groups have an amax below 2^-120.1
    (where the FP8 factor 240 / amax overflows FP32), with the weights scaled the other
    way so that the output is ordinary: gemm1 outputs of about 2^-121 (w1 2^64 times
    smaller, w2 2^120 times larger) on every path, and x 2^123 times smaller (w1 2^123
    times larger) on the paths whose x quant is this layer's (main and small_M; large_M's
    ``forward`` and the ``pq`` paths take aiter's per_1x128 quant)."""
    rank, layers = _STATE["rank"], _STATE["layers"]
    tokens = WORLD_TOKENS[WORLD][0]
    every = ["main", "main pq", "large", "large pq", "small"]
    cases = ((0, -64, 120, every), (-123, 123, 0, ["main", "small"]))
    for x_gain, w1_gain, w2_gain, paths in cases:
        scaled = _scaled_weights(weights, w1_gain, w2_gain)
        for mega in layers.values():
            mega.bind_weights(*scaled)
        seed = _STATE["case"] = _STATE.get("case", 0) + 2
        x, wts, ids = _make_inputs(tokens, rank, seed)
        stale = list(_make_inputs(tokens, rank, seed + 1, padding=False))
        x, stale[0] = x * 2.0**x_gain, stale[0] * 2.0**x_gain
        gains = (w1_gain, w2_gain)
        _run_paths(tokens, paths, (x, wts, ids), stale, False, {}, gains=gains)
    for mega in layers.values():
        mega.bind_weights(*weights)


def test_capacity_checked_before_allocation(weights):
    """A capacity whose buffers the kernels cannot address is refused before the first
    symmetric allocation: small_M at 2048 tokens per rank (a8w4: its fixed slots, WORLD x
    2048 rows per local expert, reach 2 GiB; a8w8 runs the main path there, refused at
    32768), and max_tok_per_rank 32768 on the main path and large_M (more routes than
    the plan kernels' slices hold), on 8 ranks as on 4."""
    import mori.shmem as ms

    rank = _STATE["rank"]
    small = 2048 if _STATE["quant"] == "a8w4" else 32768
    cases = {
        f"small_m_mtprs=({small},)": {
            "mtpr": MTPR,
            "small": True,
            "large": True,
            "small_mtpr": small,
        },
        "main max_tok_per_rank=32768": {"mtpr": 32768, "small": False, "large": False},
        "large max_tok_per_rank=32768": {"mtpr": 32768, "small": False, "large": True},
    }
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
    rank's or fewer than this rank's rows, and a path the call or the instance does
    not have."""
    mega = _STATE["layers"]["large"]
    n = MTPR + 1
    ids = torch.zeros((n, TOPK), dtype=torch.int32, device="cuda")
    wts = torch.zeros((n, TOPK), dtype=torch.float32, device="cuda")
    x = torch.zeros((n, H), dtype=dtypes.bf16, device="cuda")
    x_q = x.to(dtypes.fp8)
    x_scale = torch.ones((n, H // 128), dtype=torch.float32, device="cuda")
    small = {"max_tokens": SMALL_MTPR}
    other = (torch.cuda.current_device() + 1) % torch.cuda.device_count()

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
        "forward on large_M of an instance without it": (
            ValueError,
            lambda: _STATE["layers"]["alone"].forward(
                x[:1], wts[:1], ids[:1], route="large_M"
            ),
        ),
        "forward on a path that does not exist": (
            ValueError,
            lambda: mega.forward(x[:1], wts[:1], ids[:1], route="medium_M"),
        ),
    }
    for name, (error, call) in cases.items():
        try:
            call()
        except error:
            continue
        raise AssertionError(f"{name}: no {error.__name__}")


def test_routes():
    """RoutePolicy picks small_M up to small_max rows on the busiest rank (within
    small_M's capacity), the main path up to main_max rows on it and main_total over all
    ranks (a rank without rows counts its padding row), large_M above (when it may run).
    An instance picks among the paths it holds (no small_M for forward_prequant, no
    large_M after set_large_m_enabled(False)), runs its own path without counts,
    refuses counts that are not one per rank within max_tok_per_rank, and takes its
    layer's measured policy, the nearest one's (other experts per rank) or its device's
    default."""
    from aiter.ops.flydsl.kernels.mega_moe_gfx942 import routes
    from aiter.ops.flydsl.kernels.mega_moe_gfx942.mega_moe import device_cus

    small, main, large = routes.SMALL_M, routes.MAIN, routes.LARGE_M
    policy = routes.RoutePolicy(small_max=128, main_max=999, main_total=2500)
    idle = [0] * (WORLD - 1)
    picks = [
        ([1] * WORLD, {"small_rows": 128}, small),
        ([128] + idle, {"small_rows": 128}, small),
        ([128] + idle, {"small_rows": 64}, main),
        ([129] + idle, {"small_rows": 128}, main),
        ([999] + idle, {"small_rows": 128}, main),
        ([1000] + idle, {"small_rows": 128}, large),
        ([1000] + idle, {"large": False}, main),
        # 2997 rows and the idle ranks' padding rows: past main_total
        ([999] * 3 + [0] * (WORLD - 3), {}, large),
        ([800] * 3 + [0] * (WORLD - 3), {}, main),
        ([0] * WORLD, {}, main),
    ]
    for counts, kwargs, want in picks:
        got = policy.pick(counts, **kwargs)
        assert got == want, f"{counts} {kwargs}: picked {got}, expected {want}"

    mega, alone = _STATE["layers"]["large"], _STATE["layers"]["alone"]
    mega.set_large_m_enabled(True)
    assert mega.route() == large
    assert mega.route([SMALL_MTPR] + idle) == small
    assert mega.route([SMALL_MTPR] + idle, prequant=True) == main
    assert mega.route([MAIN_MAX + 1] + idle) == large
    assert mega.route(max_tokens=MAIN_MAX) == main
    mega.set_large_m_enabled(False)
    assert mega.route() == main and mega.route([MAIN_MAX + 1] + idle) == main
    mega.set_large_m_enabled(True)
    assert alone.route([1] * WORLD) == main and alone.route([MTPR] * WORLD) == main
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

    layer = {"model_dim": 5120, "inter_dim": 2304, "topk": 6, "quant": "a8w4"}
    measured = routes.policy_for(cus=80, world_size=4, experts=384, **layer)
    assert measured is routes._TUNED[(80, 4, 5120, 2304, 96, 6, "a8w4")]
    assert routes.policy_for(cus=80, world_size=4, experts=388, **layer) is measured
    assert routes.policy_for(cus=80, world_size=8, experts=384, **layer) is (
        routes._DEFAULT[80]
    )
    assert routes.policy_for(cus=1, world_size=4, experts=384, **layer) == (
        routes.RoutePolicy()
    )
    shape = {"model_dim": H, "inter_dim": I, "topk": TOPK, "quant": _STATE["quant"]}
    assert alone.route_policy == routes.policy_for(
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
    quant = _STATE["quant"]
    for name, experts in takes.items():
        assert eligible(**shape, experts=experts, quant=quant), f"{name}: refused"
    for name, kwargs in refuses.items():
        assert not eligible(**{**shape, "quant": quant, **kwargs}), f"{name}: taken"


def _summary(title, rows, rank):
    if rank == 0 and rows:
        aiter.logger.info(
            "%s summary (markdown):\n%s",
            title,
            pd.DataFrame(rows).to_markdown(index=False),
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

        quant = _STATE["quant"] = args.quant
        if quant == "a8w4":
            test_prepare_weights_checks()
        weights, ref_weights = _make_weights(rank, quant)
        weights = MegaMoEGfx942.prepare_weights(*weights, quant=quant)
        _STATE.update(rank=rank, ref_weights=ref_weights, model=args.model)
        _STATE["layers"] = {
            "large": _layer(rank, weights, MTPR, small=True, large=True),
            "alone": _layer(
                rank, weights, MTPR, small=False, large=False, policy=False
            ),
        }
        test_routes()
        test_eligible_bounds()
        test_input_checks()
        test_nan_rows_in_two_stage_block()
        test_small_m_below_one_m_tile(weights)
        test_small_m_tiny_boundary()
        test_tiny_activations(weights)
        test_capacity_checked_before_allocation(weights)
        rows = [
            test_mega_moe_gfx942(tokens, graph)
            for tokens, graph in itertools.product(args.tokens, args.graph)
        ]
        title = f"MegaMoEGfx942 {quant} {args.model}" + (
            f" +{args.redundant} experts" if args.redundant else ""
        )
        _summary(f"{title}, max_tok_per_rank {MTPR}", rows, rank)
        rows = []
        for mtpr in args.mtpr:
            # main and large_M on one instance's buffers
            _STATE["layers"] = {
                "large": _layer(rank, weights, mtpr, small=False, large=True),
            }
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
        "-q",
        "--quant",
        nargs="*",
        choices=["a8w4", "a8w8"],
        default=["a8w4"],
        help="the layer's quant: a8w4 (MXFP4 experts) or a8w8 (FP8 128x128 "
        "block-scale experts)",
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
    args = parser.parse_args()
    # 16384: the plan kernels' limit. There the receive rows pass 2 GiB (the wide
    # kernels) on 8 ranks, and on 4 at top-8.
    args.mtpr = args.mtpr or [2048, 16384]
    # one spawn of WORLD ranks per configuration
    sweep = itertools.product(args.world, args.quant, args.model, args.redundant)
    for world, quant, model, redundant in sweep:
        run = argparse.Namespace(**vars(args))
        run.world, run.quant, run.model, run.redundant = world, quant, model, redundant
        _use_model(model, world, redundant)
        if redundant < 0 or E % WORLD:
            parser.error(f"--redundant {redundant}: {E} experts over {WORLD} ranks")
        run.tokens = args.tokens or WORLD_TOKENS[WORLD]
        for tokens in run.tokens:
            ok = isinstance(tokens, tuple) and len(tokens) == WORLD
            if not ok or max(tokens) > MTPR:
                parser.error(f"--tokens takes {WORLD} counts <= {MTPR}, got {tokens}")
        reason = _skip_reason(quant, model)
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
