# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Tests and benchmark of ``MegaMoeTPGfx942`` (aiter/ops/flydsl/mega_moe_tp_gfx942.py), gfx942, ``comm_mode="ar"``
and, in the DP section, ``comm_mode="ag_rs"``.

One file, three regions (the DP mode's tests in their own section after region 2, its 15 benchmark cases after the
51 AR cases):

1. basic tests (``pytest <file> -m basic``): one case per path of the layer (tier x fused communication) and shape;
   run first after every change.
2. other coverage (``pytest <file> -m "not basic"``): what the basic tests and the benchmark cannot cover; every
   test says why.
3. benchmark (``python <file> [--cases ...]``, after the last test): the SPEC cases {tp2, tp4, ds_layer_tp4} x M in
   {1, 2, 4, ..., 32768} + {48}; cold-cache protocol, slowest rank; prints ``MF_METRIC`` / ``MF_REF``.

Shapes: tp2 / tp4 are Qwen3.8-Flash-Next (513 MXFP4 experts, the last one its fused shared expert in the last of 11
slots); ds_layer_tp4 is a DeepSeek-V4.1-Flash layer (384 MXFP4 experts, topk 6, and the FP8 shared expert as expert
E in a 7th routing column, SwiGLU limit 10); mtp_layer_tp4 is its MTP layer (128 experts, topk 3 + the shared
expert; other coverage only); ds_dp4 is the ds_layer_tp4 layer in ``comm_mode="ag_rs"`` (DP4 attention + TP4 MoE:
every rank passes its own M_r tokens and gets their output; see the DP section).

Every rank of a TP group gets the same input rows and routing (generated on rank 0 and broadcast; asserted bitwise
identical) and its own weight slice (independent random weights per rank). The reference is independent FP32 torch:
per rank the exact MXFP4 / FP8 dequantization, FP8 per-token activations and FP8 per-(token, slot) intermediate
activations (scale = amax / 240), the shared expert weighted by ATOM's rule, summed over the ranks of the group.
Acceptance: finite, calc_diff <= 1e-3 and max|y - ref| <= 4.5% max|ref|; the outputs of all ranks are bitwise
identical.

Multi-GPU runs go through a pool of 4 spawned worker processes (rank r on GPU r, world group + TP2 sub-group),
started once per session; a test sends a job (``_job_<name>``) to every rank and checks the returned results.
"""

import argparse
import importlib
import importlib.abc
import importlib.util
import itertools
import json
import multiprocessing
import os
import queue
import re
import socket
import statistics
import sys
import time
import traceback
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

SEED = int(os.environ.get("MF_SEED", "0"))
SHAPES = {
    # world, hidden, routed experts, routed topk, real per-rank inter_dim, routing ("qwen": make_inputs, "layer":
    # make_layer_inputs), FP8 shared expert (expert E in a last routing column), swiglu_limit
    "tp2": {
        "world": 2,
        "H": 2560,
        "E": 513,
        "topk": 11,
        "I": 320,
        "routing": "qwen",
        "shared": False,
        "limit": None,
    },  # Qwen3.8-Flash-Next TP2
    "tp4": {
        "world": 4,
        "H": 2560,
        "E": 513,
        "topk": 11,
        "I": 160,
        "routing": "qwen",
        "shared": False,
        "limit": None,
    },  # Qwen3.8-Flash-Next TP4
    "ds_layer_tp4": {
        "world": 4,
        "H": 5120,
        "E": 384,
        "topk": 6,
        "I": 576,
        "routing": "layer",
        "shared": True,
        "limit": 10.0,
    },  # DeepSeek-V4.1-Flash TP4 (E385 / topk 7 with the shared expert)
    "mtp_layer_tp4": {
        "world": 4,
        "H": 5120,
        "E": 128,
        "topk": 3,
        "I": 576,
        "routing": "layer",
        "shared": True,
        "limit": 10.0,
    },  # DeepSeek-V4.1-Flash MTP layer TP4 (other coverage only)
    "ds_dp4": {
        "world": 4,
        "H": 5120,
        "E": 384,
        "topk": 6,
        "I": 576,
        "routing": "layer",
        "shared": True,
        "limit": 10.0,
        "mode": "ag_rs",
    },  # DeepSeek-V4.1-Flash DP4 + TP4: comm_mode ag_rs, M_r tokens per rank (max_local_tokens: M_r)
}
SHAPE_INDEX = {name: i for i, name in enumerate(SHAPES)}
SHARED_ARGS = ("shared_w1", "shared_w1_scale", "shared_w2", "shared_w2_scale")
MAX_TOKENS = 1 << 15
POOL_WORLD = 4

FP8_MAX = 240.0
FP8_OCP_MAX = 448.0
CALC_DIFF_MAX = 1e-3
MAX_ERR_RATIO = 0.045
LAYER_ROUTED_SCALING = 1.5
_E2M1 = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)
CA, RCCL = "custom_all_reduce", "rccl_all_reduce"

START_TIMEOUT, JOB_TIMEOUT, GRACE = 300, 600, 30


def parse_case(name):
    shape, m = name.rsplit("_m", 1)
    if shape not in SHAPES:
        raise ValueError(f"unknown shape in case {name!r}")
    return shape, int(m)


def weight_seed(shape, rank, variant=0):
    return SEED * 1000 + 100 * SHAPE_INDEX[shape] + rank + 50 * variant


def input_seed(shape, M, g):
    return SEED * 1000 + 500 + 37 * SHAPE_INDEX[shape] + 4 * M + g


# Path checks. A forward's path (layer.last_path joined by ">") holds the single-GPU op's kernels (moe_a8w4.last_path:
# with a shared expert also its "shared_*" steps or "*_shared" kernels) and then the communication. The tests pin a
# known first Gate/Up kernel (a8w4_gateup*), whether a shared expert ran, exactly one communication segment -- one
# all-reduce at the end (CA / RCCL), or fused communication kernels and no all-reduce (the word "tp" in their
# "_"-separated names, e.g. a8w4_down_decode_tp, a8w4_route_sum_tp, a8w4_tp_reduce) --, and against the rules of the
# op and of the layer (_want) the tier family of that Gate/Up kernel and the fused kernels in order. Not pinned: the
# Gate/Up kernel within its tier and the other kernels (the single-GPU op's dispatch, op_tests/test_flydsl_moe_a8w4.py)
# and which all-reduce an M takes (2.2 tests the all-reduce rule on the communicator itself).
GATEUP_PREFIX, TP_WORD, SHARED_WORD, FUSED_COMM = "a8w4_gateup", "tp", "shared", "fused"
# Every Gate/Up kernel name of moe_a8w4: decode (plan / pre-quantized / deduplicated / mixed with the shared expert),
# streaming (block_m; quant: the intermediate quantized inside) and prefill (block_m x block_n x tile_k).
GATEUP_KERNEL = re.compile(
    r"a8w4_gateup_(decode(_plan)?(_pq|_dd|_mixed)?|(quant_)?stream_bm\d+|prefill_bm\d+_bn\d+_tk\d+)"
)


def gateup_tier(path):
    """The dispatch tier of a path: its first Gate/Up kernel (None without one)."""
    return next((k for k in path.split(">") if k.startswith(GATEUP_PREFIX)), None)


def comm_kind(path):
    """The communication segment of a path: CA / RCCL (one all-reduce, last, and no fused communication kernel),
    FUSED_COMM (fused communication kernels and no all-reduce), None otherwise (none, both, several,
    misplaced)."""
    kernels = path.split(">")
    ars = [k for k in kernels if k in (CA, RCCL)]
    if any(TP_WORD in k.split("_") for k in kernels):
        return None if ars else FUSED_COMM
    return ars[0] if ars == kernels[-1:] else None


def has_shared(path):
    """Whether a shared expert ran: a step or kernel with the word "shared" in its "_"-separated name."""
    return any(SHARED_WORD in k.split("_") for k in path.split(">"))


def _known_path(path):
    """A path of this implementation: a known Gate/Up kernel (tier) and exactly one communication segment."""
    tier = gateup_tier(path)
    return (
        tier is not None
        and GATEUP_KERNEL.fullmatch(tier) is not None
        and comm_kind(path) is not None
    )


def tier_family(path):
    """The tier family of a path's first Gate/Up kernel: "decode", "stream" or "prefill" (moe_a8w4._routed_tier's
    names), None without one."""
    tier = gateup_tier(path)
    if tier is None:
        return None
    if tier.startswith(f"{GATEUP_PREFIX}_decode"):
        return "decode"
    return "stream" if "stream" in tier.split("_") else "prefill"


def tp_kernels(path):
    """The fused communication kernels of a path (the word "tp"), in order."""
    return tuple(k for k in path.split(">") if TP_WORD in k.split("_"))


def _got(path):
    """What a path shows of the rules (_want): (tier family, fused communication kernels)."""
    return tier_family(path), tp_kernels(path)


# =====================================================================================================================
# Weights, inputs and the independent FP32 reference (torch only, no kernel under test)
# =====================================================================================================================
def make_weights(experts, hidden, inter, *, seed, device="cuda"):
    """Random BF16 MoE weights (generated expert by expert), quantized to standard MXFP4.

    Returns ``w1`` float4_e2m1fn_x2 [E, 2I, H/2] (rows [0, I) gate, [I, 2I) up), ``w1_scale`` float8_e8m0fnu
    [E, 2I, H/32], ``w2`` [E, H, I/2], ``w2_scale`` [E, H, I/32]. Standard deviations: w1 1/sqrt(H), w2 1/sqrt(I).
    """
    import aiter

    gen = torch.Generator(device=device).manual_seed(seed)
    mx = aiter.get_torch_quant(aiter.QuantType.per_1x32)
    h, i = hidden, inter
    out = {
        "w1": torch.empty((experts, 2 * i, h // 2), dtype=torch.uint8, device=device),
        "w1_scale": torch.empty(
            (experts, 2 * i, h // 32), dtype=torch.uint8, device=device
        ),
        "w2": torch.empty((experts, h, i // 2), dtype=torch.uint8, device=device),
        "w2_scale": torch.empty(
            (experts, h, i // 32), dtype=torch.uint8, device=device
        ),
    }
    for e in range(experts):
        v1 = torch.randn((2 * i, h), generator=gen, device=device) * h**-0.5
        v2 = torch.randn((h, i), generator=gen, device=device) * i**-0.5
        for name, value in (("w1", v1), ("w2", v2)):
            q, s = mx(value.to(torch.bfloat16), quant_dtype=torch.float4_e2m1fn_x2)
            out[name][e].copy_(q.view(torch.uint8))
            out[f"{name}_scale"][e].copy_(
                s.view(torch.uint8).reshape(out[f"{name}_scale"][e].shape)
            )
    for name in ("w1", "w2"):
        out[name] = out[name].view(torch.float4_e2m1fn_x2)
        out[f"{name}_scale"] = out[f"{name}_scale"].view(torch.float8_e8m0fnu)
    return out


def to_megamoe_layout(w):
    """Standard MXFP4 weights -> the ``MegaMoeTP`` layout: ``shuffle_weight(16, 16)`` and ``e8m0_shuffle`` of the
    [E * rows, groups] scales."""
    from aiter.ops.shuffle import shuffle_weight
    from aiter.utility import fp4_utils

    out = {}
    for name in ("w1", "w2"):
        s = w[f"{name}_scale"]
        out[name] = shuffle_weight(w[name], layout=(16, 16))
        out[f"{name}_scale"] = fp4_utils.e8m0_shuffle(
            s.reshape(s.shape[0] * s.shape[1], s.shape[2])
        )
    return out


def _fp8_rows(v):
    """float32 [N, K] -> E4M3FN [N, K] and float32 [N, 1] scales amax / 448 per row (1 for a zero row), RNE: the
    per-row format of FP4PTPC checkpoints."""
    amax = v.abs().amax(dim=1, keepdim=True)
    scale = amax / torch.full_like(amax, FP8_OCP_MAX)
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    return (v / scale).to(torch.float8_e4m3fn), scale


def make_shared_weights(hidden, inter, *, seed, device="cuda"):
    """One rank's slice of a random shared expert: ``(shared_w1, shared_w1_scale, shared_w2, shared_w2_scale)``,
    float8_e4m3fn [2I, H] (rows [0, I) gate, [I, 2I) up) and [H, I] with float32 [N, 1] per-row scales (``_fp8_rows``)
    of BF16 weights with standard deviations 1/sqrt(H) (w1) and 1/sqrt(I) (w2)."""
    gen = torch.Generator(device=device).manual_seed(seed)
    v1 = torch.randn((2 * inter, hidden), generator=gen, device=device) * hidden**-0.5
    v2 = torch.randn((hidden, inter), generator=gen, device=device) * inter**-0.5
    v1, v2 = v1.to(torch.bfloat16).float(), v2.to(torch.bfloat16).float()
    return (*_fp8_rows(v1), *_fp8_rows(v2))


def shared_kwargs(shared):
    """The ``shared_*`` keyword arguments of a shared expert tuple (none for None)."""
    return {} if shared is None else dict(zip(SHARED_ARGS, shared))


def make_inputs(tokens, hidden, experts, topk, *, seed, device="cuda"):
    """Qwen3.8 routing: ``(x, topk_weight, topk_ids)``, x BF16 [M, H] ~ N(0, 1), routing [M, topk].

    The last expert (E-1) is the fused shared expert, always in a token's last slot; the other topk-1 are uniform
    without repetition in [0, E-1), weighted by the softmax of topk-1 random logits, the shared one by sigmoid(randn).
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((tokens, hidden), generator=gen, device=device).to(torch.bfloat16)
    routed = (
        torch.rand((tokens, experts - 1), generator=gen, device=device)
        .topk(topk - 1, dim=-1)
        .indices
    )
    last = torch.full((tokens, 1), experts - 1, dtype=routed.dtype, device=device)
    ids = torch.cat([routed, last], dim=1).to(torch.int32).contiguous()
    logits = torch.randn((tokens, topk - 1), generator=gen, device=device)
    shared_w = torch.sigmoid(torch.randn((tokens, 1), generator=gen, device=device))
    weights = (
        torch.cat([torch.softmax(logits, dim=-1), shared_w], dim=1).float().contiguous()
    )
    return x, weights, ids


def make_layer_inputs(tokens, hidden, experts, topk, *, seed, device="cuda"):
    """DeepSeek-V4.1 routing with a shared expert: ``(x, topk_weight, topk_ids)``, x BF16 [M, H] ~ N(0, 1), routing
    [M, topk + 1] (ids int32, weights float32): topk distinct uniform routed experts in [0, E) weighted by the softmax
    of topk random logits times LAYER_ROUTED_SCALING, then the shared expert E with weight 1 (ATOM's convention).
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((tokens, hidden), generator=gen, device=device).to(torch.bfloat16)
    ids = (
        torch.rand((tokens, experts), generator=gen, device=device)
        .topk(topk, dim=-1)
        .indices
    )
    logits = torch.randn((tokens, topk), generator=gen, device=device)
    routed = torch.softmax(logits, dim=-1) * LAYER_ROUTED_SCALING
    ids = torch.cat([ids, torch.full_like(ids[:, :1], experts)], dim=1)
    weights = torch.cat([routed, torch.ones_like(routed[:, :1])], dim=1)
    return x, weights.float().contiguous(), ids.to(torch.int32).contiguous()


def dequant_mxfp4(q, scale):
    """Standard MXFP4 [..., N, K/2] + E8M0 [..., N, K/32] -> exact float32 [..., N, K]."""
    b = q.view(torch.uint8)
    nib = torch.stack([b & 0xF, b >> 4], dim=-1).flatten(-2).long()
    value = torch.tensor(_E2M1, dtype=torch.float32, device=b.device)[nib]
    factor = torch.exp2(scale.view(torch.uint8).to(torch.float64) - 127).float()
    return (value.unflatten(-1, (-1, 32)) * factor.unsqueeze(-1)).flatten(-2)


def dequant_fp8(w, scale):
    """FP8 [N, K] (E4M3FN or E4M3FNUZ) with float32 per-row scales ([N] / [N, 1]) or E8M0 scales of 32x32 blocks ->
    the exact float32 [N, K]."""
    v = w.float()
    if scale.dtype == torch.float32:
        return v * scale.reshape(-1, 1)
    factor = torch.exp2(scale.view(torch.uint8).double() - 127).float()
    return v * factor.repeat_interleave(32, 0).repeat_interleave(32, 1)


def quant_rows_fp8(t):
    """Quantize each row (last dim) to FP8 E4M3FNUZ and back: scale = amax / 240, q = RNE(x / scale), both IEEE
    f32 divisions (an all-zero row takes scale 1). Divides by a same-shape tensor: ``tensor / python scalar``
    becomes a multiplication by the reciprocal (up to 1 ulp off)."""
    t = t.float()
    amax = t.abs().amax(dim=-1, keepdim=True)
    scale = amax / torch.full_like(amax, FP8_MAX)
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    return (t / scale).to(torch.float8_e4m3fnuz).float() * scale


def reference(
    x, w1, w1_scale, w2, w2_scale, topk_weight, topk_ids, *, swiglu_limit=0.0
):
    """Independent FP32 MoE of one rank's routed experts -> float32 [M, H].

    Standard MXFP4 weights (``make_weights``), FP8 per-token input and FP8 per-(token, slot) intermediate,
    SiLU(gate) * up, routing weights applied after Down and summed per token. ``swiglu_limit`` L > 0 is the
    DeepSeek-V4.1 SwiGLU clamp on the f32 gate / up: gate = min(gate, L), up = clamp(up, -L, L). An id of -1 masks
    its route.
    """
    M, H = x.shape
    E, n1 = w1.shape[0], w1.shape[1]
    I, topk = n1 // 2, topk_ids.shape[1]  # noqa: E741,RUF100
    xa = quant_rows_fp8(x)
    flat = topk_ids.reshape(-1).long()
    # Masked routes sort last, as expert E, which the groups leave out.
    flat = torch.where(flat < 0, E, flat)
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=E + 1).tolist()[:E]
    tokens, slots = order // topk, order % topk
    groups, start = [], 0
    for e, n in enumerate(counts):
        if n:
            groups.append((e, tokens[start : start + n], slots[start : start + n]))
        start += n
    mid = torch.zeros((M, topk, I), dtype=torch.float32, device=x.device)
    for e, t, s in groups:
        h = xa[t] @ dequant_mxfp4(w1[e], w1_scale[e]).T
        gate, up = h[:, :I], h[:, I:]
        if swiglu_limit > 0:
            gate = gate.clamp(max=swiglu_limit)
            up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
        mid[t, s] = torch.nn.functional.silu(gate) * up
    mid = quant_rows_fp8(mid)
    out = torch.zeros((M, H), dtype=torch.float32, device=x.device)
    for e, t, s in groups:
        y = mid[t, s] @ dequant_mxfp4(w2[e], w2_scale[e]).T
        out.index_add_(0, t, y * topk_weight[t, s].float().unsqueeze(-1))
    return out


def reference_shared(x, w1, w1_scale, w2, w2_scale, *, swiglu_limit=0.0):
    """Independent FP32 shared expert of one rank's slice -> float32 [M, H] before its routing weight: the input
    quantized per row to FP8 (``quant_rows_fp8``), the exactly dequantized FP8 weights, the SwiGLU limit as in
    ``reference``, SiLU(gate) * up quantized per row, Down."""
    inter = w1.shape[0] // 2
    h = quant_rows_fp8(x) @ dequant_fp8(w1, w1_scale).T
    gate, up = h[:, :inter], h[:, inter:]
    if swiglu_limit > 0:
        gate = gate.clamp(max=swiglu_limit)
        up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
    mid = quant_rows_fp8(torch.nn.functional.silu(gate) * up)
    return mid @ dequant_fp8(w2, w2_scale).T


def shared_route_weight(topk_weight, topk_ids, experts):
    """The shared expert's weight per token (ATOM's rule): the last column's weight where the first id is >= 0 and the
    last id is the shared expert's (E), else 0."""
    live = (topk_ids[:, 0] >= 0) & (topk_ids[:, -1] == experts)
    return torch.where(live, topk_weight[:, -1].float(), 0.0)


def reference_rank(shape, raw, shared, x, topk_weight, topk_ids):
    """This rank's FP32 share of the layer's output (summed over the group by the caller): ``reference`` of its routed
    experts on the first topk routing columns, plus ``reference_shared`` of its shared expert slice times
    ``shared_route_weight``."""
    s = SHAPES[shape]
    k, limit = s["topk"], s["limit"] or 0.0
    out = reference(
        x,
        raw["w1"],
        raw["w1_scale"],
        raw["w2"],
        raw["w2_scale"],
        topk_weight[:, :k],
        topk_ids[:, :k],
        swiglu_limit=limit,
    )
    if shared is not None:
        weight = shared_route_weight(topk_weight, topk_ids, s["E"])
        out += reference_shared(x, *shared, swiglu_limit=limit) * weight.unsqueeze(-1)
    return out


def calc_diff(x, y):
    """1 - 2 sum(xy) / sum(x^2 + y^2) in float64; 0 when both are all zero."""
    x, y = x.double(), y.double()
    denominator = (x * x + y * y).sum()
    if denominator == 0:
        return 0.0
    return (1 - 2 * (x * y).sum() / denominator).item()


def check(out, ref):
    """Acceptance: finite, calc_diff <= 1e-3 and max|out - ref| <= 4.5% max|ref|."""
    o, r = out.float(), ref.float()
    if not bool(torch.isfinite(o).all()):
        return {
            "ok": False,
            "reason": "output contains NaN/Inf",
            "calc_diff": float("inf"),
            "err_ratio": float("inf"),
        }
    from aiter.test_common import checkAllclose

    diff = calc_diff(o, r)
    err = (o - r).abs().max().item() if o.numel() else 0.0
    top = r.abs().max().item() if r.numel() else 0.0
    ratio = err / top if top else (0.0 if err == 0 else float("inf"))
    # |out - ref| <= 4.5% max|ref| per element, i.e. the err_ratio bound, through Aiter's checker (mismatch fraction)
    mismatch = (
        checkAllclose(o / top, r / top, rtol=0.0, atol=MAX_ERR_RATIO, printLog=False)
        if top
        else 0.0
    )
    return {
        "ok": diff <= CALC_DIFF_MAX and ratio <= MAX_ERR_RATIO and mismatch == 0,
        "calc_diff": diff,
        "max_err": err,
        "max_ref": top,
        "err_ratio": ratio,
    }


def config_args(shape, rank, **kw):
    """The ``MegaMoeTPConfig`` fields of a shape (``kw`` overrides them)."""
    s = SHAPES[shape]
    args = {
        "rank": rank,
        "world_size": s["world"],
        "model_dim": s["H"],
        "inter_dim": s["I"],
        "experts": s["E"],
        "topk": s["topk"],
        "max_local_tokens": MAX_TOKENS // s["world"],
        "comm_mode": s.get("mode", "ar"),
        "swiglu_limit": s["limit"],
    }
    args.update(kw)
    return args


def make_config(shape, rank, **kw):
    from aiter.ops.flydsl.mega_moe_tp_gfx942 import MegaMoeTPConfig

    return MegaMoeTPConfig(**config_args(shape, rank, **kw))


# =====================================================================================================================
# Worker pool: POOL_WORLD processes, rank r on GPU r, kept for the session
# =====================================================================================================================
def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class _Pool:
    """``run(job, **kw)`` runs ``_job_<job>(state, **kw)`` on every rank and returns the per-rank results. A failed
    job (exception, dead or silent rank) kills the pool and raises with every rank's traceback; the next ``run``
    starts a new pool."""

    def __init__(self, world=POOL_WORLD):
        self.world, self.procs, self.gfx, self.seq = world, [], None, 0

    def start(self):
        if self.procs:
            return self.gfx
        ctx = multiprocessing.get_context("spawn")
        self.tasks = [ctx.Queue() for _ in range(self.world)]
        self.results = ctx.Queue()
        port = _free_port()
        self.procs = [
            ctx.Process(
                target=_worker_main,
                name=f"mega_moe_tp_gfx942_rank{r}",
                args=(r, self.world, port, self.tasks[r], self.results, os.getpid()),
            )
            for r in range(self.world)
        ]
        for p in self.procs:
            p.start()
        self.gfx = self._collect("ready", START_TIMEOUT)[0]
        return self.gfx

    def run(self, job, timeout=JOB_TIMEOUT, **kw):
        self.start()
        self.seq += 1
        for q in self.tasks:
            q.put((self.seq, job, kw))
        return self._collect(self.seq, timeout)

    def _collect(self, seq, timeout):
        got, errors = {}, {}
        deadline = time.monotonic() + timeout
        while len(got) + len(errors) < self.world and time.monotonic() < deadline:
            try:
                s, rank, status, payload = self.results.get(timeout=1.0)
            except queue.Empty:
                if any(not p.is_alive() for p in self.procs):
                    deadline = min(deadline, time.monotonic() + GRACE)
                continue
            if s != seq:
                continue
            (got if status == "ok" else errors)[rank] = payload
            if errors:  # the others may wait on the failed rank in a collective
                deadline = min(deadline, time.monotonic() + GRACE)
        if errors or len(got) < self.world:
            dead = [r for r, p in enumerate(self.procs) if not p.is_alive()]
            silent = sorted(set(range(self.world)) - set(got) - set(errors))
            self.kill()
            lines = [
                f"pool job {seq!r} failed: dead ranks {dead}, no answer from {silent}"
            ]
            lines += [f"--- rank {r} ---\n{tb}" for r, tb in sorted(errors.items())]
            raise RuntimeError("\n".join(lines))
        return [got[r] for r in range(self.world)]

    def kill(self):
        for p in self.procs:
            if p.is_alive():
                p.kill()
        for p in self.procs:
            p.join(10)
        self.procs = []

    def close(self):
        if not self.procs:
            return
        for q in self.tasks:
            q.put(None)
        for p in self.procs:
            p.join(120)
        self.kill()


def _worker_main(rank, world, port, tasks, results, ppid):
    try:
        os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
        cache = os.environ.get("FLYDSL_RUNTIME_CACHE_DIR")
        if cache:  # one cache per rank: the ranks compile the same kernels concurrently
            os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = os.path.join(cache, f"rank{rank}")
            os.makedirs(os.environ["FLYDSL_RUNTIME_CACHE_DIR"], exist_ok=True)
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
        # No device_id: with an eagerly initialized default group, torch makes the non-members of every new
        # sub-group (gloo ones too) enter an NCCL split that the members of a gloo group never join (hang).
        dist.init_process_group("nccl", rank=rank, world_size=world)
        state = _Rank(rank, world, device)
    except BaseException:  # noqa: BLE001 (reported to the parent)
        results.put(("ready", rank, "error", traceback.format_exc()))
        return
    results.put(("ready", rank, "ok", state.gfx))
    while True:
        try:
            item = tasks.get(timeout=10)
        except queue.Empty:
            if os.getppid() != ppid:  # orphaned
                return
            continue
        if item is None:
            break
        seq, job, kw = item
        try:
            results.put((seq, rank, "ok", globals()[f"_job_{job}"](state, **kw)))
        except BaseException:  # noqa: BLE001 (reported to the parent)
            results.put((seq, rank, "error", traceback.format_exc()))
    state.close()
    dist.destroy_process_group()


class _Rank:
    """Per-process state: TP groups, one layer (with its reference weights) per shape, benchmark state."""

    def __init__(self, rank, world, device):
        import aiter  # noqa: F401
        from aiter.jit.utils.chip_info import get_gfx_runtime

        self.rank, self.world, self.device = rank, world, device
        self.gfx = get_gfx_runtime()
        # size -> (RCCL group, gloo group) of ranks [0, size); created by every rank in the same order (collective)
        self.tp = {}
        for size in sorted({2, world}):
            ranks = list(range(size))
            self.tp[size] = (
                None if size == world else dist.new_group(ranks),
                dist.new_group(ranks, backend="gloo"),
            )
        self.layers = {}
        self.bench = None

    def member(self, shape):
        return self.rank < SHAPES[shape]["world"]

    def weights(self, shape, variant=0):
        """This rank's slice of the shape's weights: (routed standard MXFP4 dict, shared expert tuple or None)."""
        s = SHAPES[shape]
        seed = weight_seed(shape, self.rank, variant)
        raw = make_weights(s["E"], s["H"], s["I"], seed=seed, device=self.device)
        shared = None
        if s["shared"]:
            shared = make_shared_weights(
                s["H"], s["I"], seed=seed + 7, device=self.device
            )
        return raw, shared

    def build(self, shape, variant=0):
        """(layer, routed weights, shared weights or None) of this rank (collective over the shape's group)."""
        from aiter.ops.flydsl.mega_moe_tp_gfx942 import MegaMoeTPGfx942

        raw, shared = self.weights(shape, variant)
        group, cpu = self.tp[SHAPES[shape]["world"]]
        layer = MegaMoeTPGfx942(
            make_config(shape, self.rank),
            **to_megamoe_layout(raw),
            **shared_kwargs(shared),
            group=group,
            device=self.device,
            cpu_group=cpu,
        )
        return layer, raw, shared

    def get(self, shape):
        assert self.member(shape), f"rank {self.rank} is not in {shape}"
        if shape not in self.layers:
            self.layers[shape] = self.build(shape)
        return self.layers[shape]

    def inputs(self, shape, M, g, share=True):
        """Input group g of case (shape, M). ``share``: every rank of the group takes rank 0's copy (collective):
        ranks may break topk ties of the random routing differently, and the layer replicates the input.
        """
        s = SHAPES[shape]
        make = make_layer_inputs if s["routing"] == "layer" else make_inputs
        x, tw, ids = make(
            M,
            s["H"],
            s["E"],
            s["topk"],
            seed=input_seed(shape, M, g),
            device=self.device,
        )
        if share:
            for t in (x, tw, ids):
                dist.broadcast(t, src=0, group=self.tp[s["world"]][0])
        return x, tw, ids

    def release(self):
        """Collective over each group this rank uses: free the benchmark state and every layer."""
        if self.bench is not None:
            bench, self.bench = self.bench, None
            if bench["m7"] is not None:
                bench["m7"].close()
            bench["ar"].close()
        for shape in sorted(self.layers):
            self.layers.pop(shape)[0].close()
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()

    def close(self):
        self.release()


def _identical(t, group):
    """Whether t is bitwise the same on every rank of the group (collective)."""
    t0 = t.contiguous().clone()
    dist.broadcast(t0, src=0, group=group)
    same = torch.tensor([int(torch.equal(t0, t))], dtype=torch.int32, device=t.device)
    dist.all_reduce(same, op=dist.ReduceOp.MIN, group=group)
    return bool(same.item())


def _group_reference(state, shape, raw, shared, inputs):
    """The FP32 reference of the layer: ``reference_rank`` summed over the shape's group (collective)."""
    ref = reference_rank(shape, raw, shared, *inputs)
    dist.all_reduce(ref, group=state.tp[SHAPES[shape]["world"]][0])
    return ref


def _verify(state, shape, raw, shared, inputs, y):
    """Check this rank's output y against the FP32 reference summed over the group; bitwise identity of y and of
    the inputs over the group (collective)."""
    group = state.tp[SHAPES[shape]["world"]][0]
    res = check(y, _group_reference(state, shape, raw, shared, inputs))
    res["identical"] = _identical(y, group)
    res["inputs_identical"] = all(_identical(t, group) for t in inputs)
    return res


def _want_op(layer, M, dp=False):
    """What the rules of the op (moe_a8w4) and of the layer give an M-row batch of ``layer`` (dp: the ag_rs mode,
    M = world * M_r) from its first Gate/Up kernel on: (the tier family of that kernel, the fused communication
    kernels after it in order), from the modules' constants and dispatch functions (DECODE_TIER_MAX_M,
    DECODE_TP_MAX_M, FUSED_MIN_*, STREAM_ROUTES_MIN_I, the workspace's mid_m, STREAM_*SPEC*, CHUNK_SPEC, the op's tier
    rules). Building the
    hooks launches nothing; the first batch past a CHUNK_SPEC limit acquires the SDMA queues (collective: every rank
    of the group evaluates it at the same point)."""
    from aiter.ops.flydsl import mega_moe_tp_gfx942 as tp
    from aiter.ops.flydsl import moe_a8w4 as op

    w, topk = layer._weights, layer.cfg.topk
    H, I, E = w.hidden, w.inter_padded, w.experts
    tiles, dmax = (None,) * 3, layer._decode_tier_max_m()
    # in the ag_rs mode the home rows (a 16-byte aligned tensor, the layer's)
    rs, home = ("_rs", torch.empty(8, device=layer.device)) if dp else ("", None)
    mode = None
    if layer._shared:
        # the op's shared modes (moe_a8w4._moe_shared): the mixed decode, else folded on _fold_tier's tier (the
        # mixed Gate/Up with the slot-pair Down launches the fold's Down name, see 2.15)
        mixed = op._mixed_decode(M, w, topk, tiles, dmax)
        mode = "mixed" if mixed else "fold"
        tier = "decode" if mixed else op._fold_tier(M, w, topk, tiles, dmax)
    else:
        tier = op._routed_tier(M, H, I, topk, E, *tiles, dmax)
    if tier == "decode":
        if not layer._decode_fuses(M):
            return tier, ()
        if mode == "mixed":
            return tier, (f"a8w4_down_decode_mixed_tp{rs}",)
        pairs = op._slot_pair_offsets_fit(w) and op._decode_fits(H, I, topk, True)
        wide = H in op.DECODE_WIDE_HIDDEN and M >= op.DECODE_WIDE_DEDUP_MIN_M
        first = min(op.DECODE_PREQUANT_MIN_M, tp.DECODE_TP_PREQUANT_MIN_M)
        # the fold adds the shared expert in the slot-pair Down at any M
        pq = mode == "fold" or (pairs and (wide or M >= first))
        name = "a8w4_down_decode" + ("_pq" if pq else "")
        return tier, (name + ("_shared" if mode == "fold" else "") + f"_tp{rs}",)
    bm = op._stream_block_m(M, topk, E, H) if tier == "stream" else 64
    # the streaming Down's atomics (the layer's route rows, _TPHooks.stream_routes, from STREAM_ROUTES_MIN_I on)
    atomic = tier == "stream" and not layer._stream_routes()
    if layer._fuses(M):
        if tier == "stream":
            down, kind = layer._stream_down(M, [], home), "stream"
        else:
            down, kind = layer._prefill_down(M, [], home), "prefill"
        if down is None:
            return tier, (f"a8w4_tp_reduce{rs}",)
        # token chunks (the layer's CHUNK_SPEC): one one-shot Down per chunk
        chunks = len(getattr(down, "chunks", ((None,),))[0])
        return tier, (f"a8w4_down_{kind}_bm{bm}_tp{rs}",) * chunks + ("a8w4_tp_reduce",)
    if layer._mid_fuses(M) and not atomic:
        return tier, (f"a8w4_route_sum_tp{rs}",)
    return tier, ()


def _want(layer, M, dp=False):
    """What the rules give an M-row batch of ``layer`` (dp: the ag_rs mode, M = world * M_r): _want_op's (tier
    family, fused communication kernels), in the ag_rs mode after the fused entry (``a8w4_quant_ag_tp``: the rows
    gathered quantized) where the layer's own rule (``_entry_fuses``) takes it; a layer without that rule all-gathers
    its input (no fused entry). Evaluating the rule launches nothing."""
    tier, kernels = _want_op(layer, M, dp)
    entry = getattr(layer, "_entry_fuses", None) if dp else None
    # the routing's width (a shared expert's column last) and a 16-byte aligned output (the layer's partial sums)
    width = layer.cfg.topk + (1 if layer._shared else 0)
    if entry is not None and entry(M, width, torch.empty(8, device=layer.device)):
        kernels = ("a8w4_quant_ag_tp",) + kernels
    return tier, kernels


def _job_check(state, shape, tokens):
    """forward + verify of input group 0 for each M in tokens; the path and what the rules give it (_want)."""
    if not state.member(shape):
        return None
    layer, raw, shared = state.get(shape)
    rows = []
    for M in tokens:
        inputs = state.inputs(shape, M, 0)
        y = layer.forward(*inputs)
        path = ">".join(layer.last_path)
        rows.append(
            dict(
                M=M,
                path=path,
                want=_want(layer, M),
                got=_got(path),
                **_verify(state, shape, raw, shared, inputs, y),
            )
        )
    return rows


def _member_rows(results, shape):
    rows = []
    for rank, part in enumerate(results):
        if rank < SHAPES[shape]["world"]:
            assert part is not None, f"rank {rank} of {shape} returned nothing"
            rows += [dict(r, rank=rank) for r in part]
        else:
            assert part is None, f"rank {rank} is not in {shape}"
    return rows


def _assert_verified(rows):
    bad = [
        r for r in rows if not (r["ok"] and r["identical"] and r["inputs_identical"])
    ]
    assert not bad, "wrong or rank-dependent outputs:\n" + "\n".join(map(str, bad))


def _assert_paths(rows, shared):
    """Every row's path (_job_check): a known one, with the shared expert or without, and what the rules give its M
    (_want: the tier family and the fused communication kernels)."""
    bad = [
        r
        for r in rows
        if not (
            _known_path(r["path"])
            and has_shared(r["path"]) == shared
            and r["got"] == r["want"]
        )
    ]
    assert not bad, f"paths off the rules (shared expert {shared}):\n" + "\n".join(
        f"rank {r['rank']} M={r['M']}: want {r['want']}, got {r['got']}, path {r['path']}"
        for r in bad
    )


@pytest.fixture(scope="session")
def pool():
    if torch.cuda.device_count() < POOL_WORLD:
        pytest.skip(f"needs {POOL_WORLD} GPUs, found {torch.cuda.device_count()}")
    p = _Pool()
    try:
        gfx = p.start()
        if gfx != "gfx942":
            pytest.skip(f"MegaMoeTPGfx942 runs on gfx942 only (found {gfx})")
        yield p
    finally:
        p.close()


# =====================================================================================================================
# Region 1: basic tests (-m basic): one case per path of this layer x shape -- the decode tier with the sum in the
# Down decode kernel (per route, by slot pair on pre-quantized rows, the mixed routed + shared decode -- from two rows
# on with the exchange deferred --, the mixed Gate/Up with the slot-pair Down computing the shared expert's Down), the
# streaming tier with the custom all-reduce, with sum_tp (DeepSeek-V4.1 TP4 from DECODE_TIER_MAX_M's 6 rows on, the
# shared expert on a side stream), with tp_reduce (copying after the atomic streaming Down) and with the sum streamed
# out of the Down (down_tp), the prefill tier with down_tp (TP2 from CHUNK_SPEC's 8192 rows on in token chunks with
# the one-shot SDMA sum). Each checks the output against the FP32 reference and the path (_assert_paths): the tier
# family and the fused communication kernels the rules give that M (_want; each case's comment names today's),
# whether the shared expert ran and exactly one communication segment.
# =====================================================================================================================
# the mixed Gate/Up (the shared expert in the last column) launches under the per-route Gate/Up's name: one decode
# Gate/Up kernel family (decode_a8w4.compile_a8w4_gateup_decode_mixed with / without SHARED)
DEC, PQ, DD, MIX = (
    "a8w4_gateup_decode",
    "a8w4_gateup_decode_pq",
    "a8w4_gateup_decode_dd",
    "a8w4_gateup_decode",
)
ST16, ST32, ST64 = (f"a8w4_gateup_stream_bm{b}" for b in (16, 32, 64))
ST32Q, ST64Q = (f"a8w4_gateup_quant_stream_bm{b}" for b in (32, 64))
PF = "a8w4_gateup_prefill_bm64_bn128_tk128"

BASIC = [
    # decode tier: the sum in the Down decode kernel (decode_tp)
    ("tp2", 1),  # a8w4_down_decode_tp: one workgroup per route
    ("tp4", 8),  # a8w4_down_decode_pq_tp: Down on pre-quantized rows, by slot pair
    ("tp2", 6),  # the same at TP2's decode tier limit (DECODE_TIER_MAX_M)
    ("ds_layer_tp4", 1),  # a8w4_down_decode_mixed_tp: routed + shared in two kernels
    ("ds_layer_tp4", 2),  # the same with the exchange of token pairs deferred (DEFER)
    (
        "ds_layer_tp4",
        4,
    ),  # pair: a8w4_gateup_decode (mixed) > a8w4_row_quant_decode > a8w4_down_decode_pq_shared_tp
    (
        "ds_layer_tp4",
        8,
    ),  # past the decode tier (6): a8w4_down_stream_bm16 > a8w4_route_sum_tp, the shared GEMMs on a side stream
    # streaming tier: weights streamed once per expert block
    ("tp2", 256),  # the custom all-reduce after the atomic streaming Down
    ("ds_layer_tp4", 64),  # a8w4_route_sum_tp: the route sum and the sum in one kernel
    ("tp4", 256),  # a8w4_tp_reduce copying the atomic streaming Down's sums
    (
        "tp4",
        1024,
    ),  # a8w4_gateup_stream_bm32 > a8w4_row_quant_fp8 > a8w4_down_stream_bm32_tp > a8w4_tp_reduce
    (
        "tp4",
        2048,
    ),  # block 64: the intermediate quantized in a8w4_gateup_quant_stream_bm64
    ("ds_layer_tp4", 1280),  # a8w4_down_stream_bm32_tp, the shared expert folded in
    # prefill tier: sorted 64-row blocks, a8w4_down_prefill_bm64_tp > a8w4_tp_reduce
    ("tp2", 4096),  # below CHUNK_SPEC's token chunks (M 2048 streams)
    ("tp4", 4096),  # blocks of 64 from the start (TILE_K 128)
    ("ds_layer_tp4", 2048),  # the shared expert's GEMMs ahead of the routed ones
    ("tp2", 8192),  # 2 token chunks (a8w4_chunk_blocks): a one-shot Down each, SDMA
]


@pytest.mark.basic
@pytest.mark.parametrize("shape,M", BASIC, ids=[f"{s}_m{m}" for s, m in BASIC])
def test_basic(pool, shape, M):
    rows = _member_rows(pool.run("check", shape=shape, tokens=[M]), shape)
    _assert_verified(rows)
    _assert_paths(rows, SHAPES[shape]["shared"])


# =====================================================================================================================
# Region 2: other coverage (-m "not basic"). Not here: full-precision checks of the 51 SPEC cases -- the benchmark
# verifies every timed output against the reference (and the cross-rank identity) and fails otherwise --, and the
# dispatch boundaries of the single-GPU op (op_tests/test_flydsl_moe_a8w4.py tests both sides of each). This layer's
# own dispatch -- the op's decode tier limit (DECODE_TIER_MAX_M) and the batches each fused kernel takes -- is tested
# on both sides of each boundary in 2.12 (D.10 in the ag_rs mode), the all-reduce rule in 2.2.
# =====================================================================================================================
# --- 2.1 DeepSeek-V4.1's MTP layer ----------------------------------------------------------------------------------
# Why: the benchmark and the basic tests take the SPEC shapes only; the MTP layer (128 routed experts, topk 3 + the
# shared expert) reaches shared-expert paths at other M than ds_layer_tp4: the mixed routed + shared decode still at
# 4 rows, and at 1280 rows the block-64 streaming Gate/Up after the shared expert's GEMMs with the prefill Down and
# the sum streamed out of it (ds_layer_tp4 streams with blocks 16 / 32 and their streaming Down only).
MTP_TOKENS = (4, 1280)


def test_mtp_layer(pool):
    shape = "mtp_layer_tp4"
    rows = _member_rows(pool.run("check", shape=shape, tokens=list(MTP_TOKENS)), shape)
    _assert_verified(rows)
    _assert_paths(rows, True)


# --- 2.2 the all-reduce rule ------------------------------------------------------------------------------------
# Why: which all-reduce a forward takes is pinned nowhere else (fusing the communication changes it). Here the
# layer's communicator itself sums BF16 [rows, 2560] tensors on both sides of AR_RCCL_MIN_BYTES (TP2 and TP4): the
# custom all-reduce below, RCCL from there on, both exact (sums of small integers).
def _ar_rows(world, hidden):
    """(rows, expected all-reduce) on both sides of the RCCL threshold of a TP size, BF16 rows of ``hidden``."""
    from aiter.ops.flydsl.mega_moe_tp_gfx942 import AR_RCCL_MIN_BYTES

    # the first row count at or above the threshold
    first = -(-AR_RCCL_MIN_BYTES[world] // (2 * hidden))
    return ((first - 1, CA), (first, RCCL))


def _job_ar_rule(state, shape):
    if not state.member(shape):
        return None
    s, dev = SHAPES[shape], state.device
    comm, w = state.get(shape)[0]._comm, s["world"]
    rows = []
    for M, kind in _ar_rows(w, s["H"]):
        gen = torch.Generator(device=dev).manual_seed(SEED + M)
        base = torch.randint(-8, 9, (M, s["H"]), generator=gen, device=dev)
        y = (base * (state.rank + 1)).to(torch.bfloat16)
        uses_custom = comm.uses_custom(y)
        out = comm.all_reduce(y)
        torch.cuda.synchronize(dev)
        exact = torch.equal(out, (base * (w * (w + 1) // 2)).to(torch.bfloat16))
        rows.append(
            {
                "M": M,
                "want": kind,
                "last": comm.last,
                "uses_custom": uses_custom,
                "bytes": y.numel() * 2,
                "exact": exact,
            }
        )
    return rows


@pytest.mark.parametrize("shape", ["tp2", "tp4"])
def test_all_reduce_rule(pool, shape):
    for rank, rows in enumerate(pool.run("ar_rule", shape=shape)):
        if rank >= SHAPES[shape]["world"]:
            assert rows is None
            continue
        for r in rows:
            assert (
                r["last"] == r["want"]
                and r["uses_custom"] == (r["want"] == CA)
                and r["exact"]
            ), f"rank {rank}: {r}"


# --- 2.3 out=, M = 0 --------------------------------------------------------------------------------------------
# Why: the benchmark and the basic tests never pass ``out`` and never send M = 0. ``out`` (NaN-filled) must hold the
# output whichever exit runs: TP4 8 rows (the sum in the Down decode kernel), 64 (the custom all-reduce returns a new
# tensor, copied back) and 4096 (the prefill Down's sum, tp_reduce), DeepSeek-V4.1 TP4 64 rows (sum_tp, shared
# expert). M = 0 returns an empty output and launches nothing.
OUT_ARG_CASES = (("tp4", 8), ("tp4", 64), ("tp4", 4096), ("ds_layer_tp4", 64))


def _job_out_arg(state):
    rows, empty = [], []
    for shape, M in OUT_ARG_CASES:
        layer, raw, shared = state.get(shape)
        inputs = state.inputs(shape, M, 1)
        out = torch.full(
            (M, SHAPES[shape]["H"]),
            float("nan"),
            dtype=torch.bfloat16,
            device=state.device,
        )
        y = layer.forward(*inputs, out=out)
        rows.append(
            dict(
                shape=shape,
                M=M,
                path=">".join(layer.last_path),
                returned_out=y is out,
                **_verify(state, shape, raw, shared, inputs, out),
            )
        )
    for shape in ("tp4", "ds_layer_tp4"):
        s, layer = SHAPES[shape], state.get(shape)[0]
        width = s["topk"] + int(s["shared"])
        y = layer.forward(
            torch.empty((0, s["H"]), dtype=torch.bfloat16, device=state.device),
            torch.empty((0, width), dtype=torch.float32, device=state.device),
            torch.empty((0, width), dtype=torch.int32, device=state.device),
        )
        empty.append((shape, tuple(y.shape), tuple(layer.last_path)))
    return {"rows": rows, "empty": empty}


def test_out_argument_and_empty_batch(pool):
    for rank, res in enumerate(pool.run("out_arg")):
        _assert_verified(res["rows"])
        assert [(r["shape"], r["M"]) for r in res["rows"]] == list(OUT_ARG_CASES)
        for r in res["rows"]:
            assert r["returned_out"] and _known_path(
                r["path"]
            ), f"rank {rank}: forward(out=...) did not return out or ran an unknown path: {r}"
        assert res["empty"] == [
            (shape, (0, SHAPES[shape]["H"]), ()) for shape in ("tp4", "ds_layer_tp4")
        ], res["empty"]


# --- 2.4 repeated calls across tiers, reset, error flags --------------------------------------------------------
# Why: the benchmark repeats one case at a time and the basic tests call each case once; here one instance jumps
# between decode / streaming / prefill (cached plans and buffers of the op; with the shared expert also its side
# stream; the cross-rank state of the fused communication kernels -- epochs, inboxes, parities -- from one kernel
# and batch size to another), calls reset() in between, and the watchdog API (check_errors / poll_errors /
# error_flag) is read afterwards.
REPEAT = {
    "tp2": (1, 2048, 48, 4096, 16, 256, 1),
    "ds_layer_tp4": (1, 2048, 8, 64, 4),
}


def _job_repeat(state):
    res = {}
    for shape, tokens in REPEAT.items():
        if not state.member(shape):
            continue
        layer, raw, shared = state.get(shape)
        rows = []
        for M in tokens:
            for g in (0, 1):
                inputs = state.inputs(shape, M, g)
                y = layer.forward(*inputs)
                rows.append(
                    dict(
                        M=M,
                        g=g,
                        path=">".join(layer.last_path),
                        **_verify(state, shape, raw, shared, inputs, y),
                    )
                )
            layer.reset()
        layer.check_errors()
        res[shape] = {
            "rows": rows,
            "poll": layer.poll_errors(),
            "flag": int(layer.error_flag().abs().max().item()),
        }
    return res


def test_repeated_calls_and_reset(pool):
    for rank, res in enumerate(pool.run("repeat")):
        assert sorted(res) == sorted(s for s in REPEAT if rank < SHAPES[s]["world"])
        for shape, r in res.items():
            _assert_verified(r["rows"])
            assert all(_known_path(x["path"]) for x in r["rows"]), r["rows"]
            assert (
                r["poll"] == 0 and r["flag"] == 0
            ), f"rank {rank} {shape}: error flags {r}"


# --- 2.5 TP2 / TP4 groups interleaved ---------------------------------------------------------------------------
# Why: the benchmark and the basic tests run one shape after another; here ranks 0 and 1 interleave forwards of a
# TP2 layer and of two TP4 layers (which share one communicator) while ranks 2 and 3 run only the TP4 ones.
ALTERNATE = (
    ("tp2", 8),
    ("tp4", 64),
    ("ds_layer_tp4", 16),
    ("tp2", 4096),
    ("tp4", 1),
    ("ds_layer_tp4", 48),
    ("tp2", 1),
)


def _job_alternate(state):
    rows = []
    for shape, M in ALTERNATE:
        if not state.member(shape):
            continue
        layer, raw, shared = state.get(shape)
        inputs = state.inputs(shape, M, 3)
        y = layer.forward(*inputs)
        rows.append(
            dict(
                shape=shape,
                M=M,
                path=">".join(layer.last_path),
                **_verify(state, shape, raw, shared, inputs, y),
            )
        )
    return rows


def test_tp2_tp4_interleaved(pool):
    for rank, rows in enumerate(pool.run("alternate")):
        expect = [(s, m) for s, m in ALTERNATE if rank < SHAPES[s]["world"]]
        assert [(r["shape"], r["M"]) for r in rows] == expect
        _assert_verified(rows)
        assert all(_known_path(r["path"]) for r in rows), rows


# --- 2.6 set_weights --------------------------------------------------------------------------------------------
# Why: the benchmark and the basic tests construct each layer once with one set of weights; set_weights converts
# another layer's weights in place (routed experts, and the shared expert's) and must switch every later forward to
# them (and back).
SET_WEIGHTS = {"tp4": (16, 256), "ds_layer_tp4": (4, 64)}


def _job_set_weights(state):
    res = {}
    for shape, tokens in SET_WEIGHTS.items():
        layer, raw, shared = state.get(shape)
        raw2, shared2 = state.weights(shape, variant=1)
        rows = []
        try:
            layer.set_weights(**to_megamoe_layout(raw2), **shared_kwargs(shared2))
            for M in tokens:
                inputs = state.inputs(shape, M, 2)
                y = layer.forward(*inputs)
                rows.append(
                    dict(
                        weights=2,
                        M=M,
                        path=">".join(layer.last_path),
                        **_verify(state, shape, raw2, shared2, inputs, y),
                    )
                )
        finally:
            layer.set_weights(**to_megamoe_layout(raw), **shared_kwargs(shared))
        inputs = state.inputs(shape, tokens[0], 2)
        y = layer.forward(*inputs)
        rows.append(
            dict(
                weights=1,
                M=tokens[0],
                path=">".join(layer.last_path),
                **_verify(state, shape, raw, shared, inputs, y),
            )
        )
        res[shape] = rows
    return res


def test_set_weights(pool):
    for res in pool.run("set_weights"):
        assert sorted(res) == sorted(SET_WEIGHTS)
        for shape, rows in res.items():
            _assert_verified(rows)
            assert [r["weights"] for r in rows] == [2] * len(SET_WEIGHTS[shape]) + [1]
            assert all(has_shared(r["path"]) == SHAPES[shape]["shared"] for r in rows)


# --- 2.7 CUDA graph capture and replay --------------------------------------------------------------------------
# Why: the benchmark and the basic tests run eagerly; serving captures the decode batches in CUDA graphs. After
# prepare(), forward is captured once (static input / output buffers) and replayed on two other input groups, once
# per exit: the sum in the Down decode kernel (TP2 6; DeepSeek-V4.1 TP4 1, the mixed decode, 2, the same with the
# exchange deferred, and 4, the mixed Gate/Up with the slot-pair Down), the custom all-reduce (TP4 64), sum_tp
# (DeepSeek-V4.1 TP4 8 and 64, the shared expert on its side stream), the sum streamed out of the streaming Down
# (TP4 2048) and of the prefill Down (TP2 4096, DeepSeek-V4.1 TP4 2048; TP2 8192 in token chunks with the one-shot
# SDMA sum, the queues acquired by prepare()). The captured path is the one the rules give (_want).
GRAPH_CASES = [
    ("tp2", 6),
    ("tp4", 64),
    ("tp4", 2048),
    ("tp2", 4096),
    ("tp2", 8192),
    ("ds_layer_tp4", 1),
    ("ds_layer_tp4", 2),
    ("ds_layer_tp4", 4),
    ("ds_layer_tp4", 8),
    ("ds_layer_tp4", 64),
    ("ds_layer_tp4", 2048),
]


def _job_graph(state, shape, M):
    if not state.member(shape):
        return None
    layer, raw, shared = state.get(shape)
    dev = state.device
    layer.prepare([-(-M // SHAPES[shape]["world"])])
    xs, tws, idss = (t.clone() for t in state.inputs(shape, M, 0))
    ys = torch.empty_like(xs)
    side = torch.cuda.Stream(device=dev)
    side.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(side):
        layer.forward(xs, tws, idss, out=ys)
    torch.cuda.current_stream(dev).wait_stream(side)
    torch.cuda.synchronize(dev)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        layer.forward(xs, tws, idss, out=ys)
    path = ">".join(layer.last_path)
    want = _want(layer, M)
    rows = []
    for g in (1, 2):
        inputs = state.inputs(shape, M, g)
        for static, t in zip((xs, tws, idss), inputs):
            static.copy_(t)
        graph.replay()
        torch.cuda.synchronize(dev)
        rows.append(
            dict(
                M=M,
                g=g,
                path=path,
                want=want,
                got=_got(path),
                **_verify(state, shape, raw, shared, inputs, ys),
            )
        )
    graph.reset()
    return rows


@pytest.mark.parametrize(
    "shape,M", GRAPH_CASES, ids=[f"{s}_m{m}" for s, m in GRAPH_CASES]
)
def test_cuda_graph(pool, shape, M):
    rows = _member_rows(pool.run("graph", shape=shape, M=M), shape)
    _assert_verified(rows)
    _assert_paths(rows, SHAPES[shape]["shared"])


# --- 2.8 default communicators ----------------------------------------------------------------------------------
# Why: the benchmark and the other tests pass explicit TP / gloo groups; with group=None and cpu_group=None the
# layer uses the default group and creates its gloo group itself (collective), sums over them (8 and 48 rows) and
# close() releases both.
DEFAULT_COMM_TOKENS = (8, 48)


def _job_default_comm(state):
    from aiter.ops.flydsl.mega_moe_tp_gfx942 import MegaMoeTPGfx942

    shape = "tp4"
    _, raw, _ = state.get(shape)
    layer = MegaMoeTPGfx942(
        make_config(shape, state.rank), **to_megamoe_layout(raw), device=state.device
    )
    try:
        rows = []
        for M in DEFAULT_COMM_TOKENS:
            inputs = state.inputs(shape, M, 0)
            y = layer.forward(*inputs)
            rows.append(
                dict(
                    M=M,
                    path=">".join(layer.last_path),
                    **_verify(state, shape, raw, None, inputs, y),
                )
            )
        return rows
    finally:
        layer.close()


def test_default_communicators(pool):
    for rows in pool.run("default_comm"):
        _assert_verified(rows)
        assert [r["M"] for r in rows] == list(DEFAULT_COMM_TOKENS), rows
        assert all(_known_path(r["path"]) for r in rows), rows


# --- 2.9 rejected configurations and arguments ------------------------------------------------------------------
# Why: the benchmark and the basic tests pass valid arguments only. Every rank constructs the TP4 and DeepSeek-V4.1
# layers (collective), then rank 0 alone: every check raises before any collective (constructor checks before the
# communicator; set_weights checks before converting; forward checks before launching). With a shared expert: a
# partial set, an argument that is no tensor, no FP8 / two FP8 formats, two scale formats, scales of another shape
# or dtype, other shapes than [2I, H] / [H, I], another device, NaN elements / E8M0 codes / scales; set_weights that
# adds or drops the shared expert; a routing of the routed width only.
def _job_errors(state):
    import aiter.ops.flydsl.mega_moe_tp_gfx942 as mod
    from aiter import ActivationType

    shape, ds = "tp4", "ds_layer_tp4"
    layer, raw, _ = state.get(shape)
    ds_layer, ds_raw, ds_shared = state.get(ds)
    if state.rank != 0:
        return None
    s, dev = SHAPES[shape], state.device
    w, wd = to_megamoe_layout(raw), to_megamoe_layout(ds_raw)
    group, cpu = state.tp[s["world"]]
    x, tw, ids = state.inputs(shape, 8, 0, share=False)
    xd, twd, idsd = state.inputs(ds, 8, 0, share=False)
    rows = MAX_TOKENS + 1
    big = (
        torch.zeros((rows, s["H"]), dtype=torch.bfloat16, device=dev),
        tw[:1].expand(rows, -1).contiguous(),
        ids[:1].expand(rows, -1).contiguous(),
    )

    def build(cfg=None, **weights):
        return mod.MegaMoeTPGfx942(
            make_config(shape, **{"rank": 0, **(cfg or {})}),
            **dict(w, **weights),
            group=group,
            device=dev,
            cpu_group=cpu,
        )

    def build_ds(**shared):
        return mod.MegaMoeTPGfx942(
            make_config(ds, 0),
            **wd,
            **dict(shared_kwargs(ds_shared), **shared),
            group=group,
            device=dev,
            cpu_group=cpu,
        )

    def on_gfx950():
        real = mod.get_gfx_runtime
        mod.get_gfx_runtime = lambda: "gfx950"
        try:
            return build()
        finally:
            mod.get_gfx_runtime = real

    w1s, s1s, w2s, s2s = ds_shared
    H, inter = SHAPES[ds]["H"], SHAPES[ds]["I"]

    def blocks(rows_, cols, code=127):
        return torch.full(
            (rows_ // 32, cols // 32), code, dtype=torch.uint8, device=dev
        )

    nan_w1 = w1s.clone()
    nan_w1.view(torch.uint8)[0, 0] = 0x7F
    inf_s1 = s1s.clone()
    inf_s1[0] = float("inf")
    cases = [
        ("not gfx942", on_gfx950, ValueError, "gfx942"),
        (
            "comm_mode unknown",
            lambda: build({"comm_mode": "a2a"}),
            ValueError,
            "comm_mode",
        ),
        (
            "activation Gelu",
            lambda: build({"activation": ActivationType.Gelu}),
            ValueError,
            "activation",
        ),
        (
            "gfx950 act_dtype",
            lambda: build({"act_dtype": "fp8"}),
            ValueError,
            "gfx950",
        ),
        ("gfx950 lb_min", lambda: build({"lb_min": 1}), ValueError, "gfx950"),
        (
            "comm_dtype unknown",
            lambda: build({"comm_dtype": "int8"}),
            ValueError,
            "comm_dtype",
        ),
        (
            "ar_gather fp8",
            lambda: build({"ar_gather": "fp8"}),
            ValueError,
            "ar_gather",
        ),
        (
            "swiglu_limit < 0",
            lambda: build({"swiglu_limit": -1.0}),
            ValueError,
            "swiglu_limit",
        ),
        ("rank mismatch", lambda: build({"rank": 1}), ValueError, "rank"),
        ("w1 shape", lambda: build(w1=w["w1"][:, :-16]), ValueError, "w1"),
        ("w2 dtype", lambda: build(w2=w["w2"].view(torch.int8)), TypeError, "w2"),
        (
            "w1_scale shape",
            lambda: build(w1_scale=w["w1_scale"][:-256]),
            ValueError,
            "scale",
        ),
        (
            "w1_scale E8M0 NaN code",
            lambda: build(
                w1_scale=w["w1_scale"]
                .view(torch.uint8)
                .clone()
                .fill_(255)
                .view(w["w1_scale"].dtype)
            ),
            ValueError,
            "255",
        ),
        (
            "model_dim not a multiple of 512",
            lambda: build({"model_dim": s["H"] + 256}),
            ValueError,
            "model_dim",
        ),
        (
            "max_local_tokens < 1",
            lambda: build({"max_local_tokens": 0}),
            ValueError,
            "max_local_tokens",
        ),
        (
            "shared: a partial set",
            lambda: build_ds(shared_w2_scale=None),
            ValueError,
            "needs all of",
        ),
        (
            "shared: no tensor",
            lambda: build_ds(shared_w1=[0.0]),
            TypeError,
            "must be a tensor",
        ),
        (
            "shared: uint8 weight",
            lambda: build_ds(shared_w1=w1s.view(torch.uint8)),
            ValueError,
            "float8_e4m3fn",
        ),
        (
            "shared: E4M3FN and E4M3FNUZ",
            lambda: build_ds(shared_w2=w2s.view(torch.float8_e4m3fnuz)),
            ValueError,
            "one FP8 format",
        ),
        (
            "shared: per-row and 32x32 block scales",
            lambda: build_ds(shared_w2_scale=blocks(H, inter)),
            ValueError,
            "one format",
        ),
        (
            "shared: per-row scale shape",
            lambda: build_ds(shared_w1_scale=s1s[:-1]),
            ValueError,
            "per-row float32 scales",
        ),
        (
            "shared: block scale shape",
            lambda: build_ds(
                shared_w1_scale=blocks(2 * inter, H)[:-1],
                shared_w2_scale=blocks(H, inter),
            ),
            ValueError,
            "32x32 blocks",
        ),
        (
            "shared: bfloat16 scales",
            lambda: build_ds(
                shared_w1_scale=s1s.bfloat16(), shared_w2_scale=s2s.bfloat16()
            ),
            ValueError,
            "must be float32 per-row scales",
        ),
        (
            "shared: w1 rows",
            lambda: build_ds(shared_w1=w1s[:-32], shared_w1_scale=s1s[:-32]),
            ValueError,
            "shapes must match",
        ),
        (
            "shared: on the CPU",
            lambda: build_ds(shared_w2_scale=s2s.cpu()),
            ValueError,
            "is on cpu",
        ),
        (
            "shared: NaN element",
            lambda: build_ds(shared_w1=nan_w1),
            ValueError,
            "NaN elements",
        ),
        (
            "shared: non-finite per-row scale",
            lambda: build_ds(shared_w1_scale=inf_s1),
            ValueError,
            "non-finite",
        ),
        (
            "shared: E8M0 NaN code",
            lambda: build_ds(
                shared_w1_scale=blocks(2 * inter, H, 255),
                shared_w2_scale=blocks(H, inter),
            ),
            ValueError,
            "255",
        ),
        (
            "set_weights adds a shared expert",
            lambda: layer.set_weights(
                **w,
                **shared_kwargs(
                    make_shared_weights(s["H"], s["I"], seed=SEED + 9, device=dev)
                ),
            ),
            ValueError,
            "keep that",
        ),
        (
            "set_weights drops the shared expert",
            lambda: ds_layer.set_weights(**wd),
            ValueError,
            "keep that",
        ),
        ("x dtype", lambda: layer.forward(x.float(), tw, ids), ValueError, "x must be"),
        (
            "x hidden",
            lambda: layer.forward(x[:, :-512], tw, ids),
            ValueError,
            "x must be",
        ),
        (
            "topk shape",
            lambda: layer.forward(x, tw[:, :-1], ids[:, :-1]),
            ValueError,
            "topk",
        ),
        (
            "shared: routing without the shared column",
            lambda: ds_layer.forward(xd, twd[:, :-1], idsd[:, :-1]),
            ValueError,
            "topk",
        ),
        (
            "rows > max_local_tokens x world",
            lambda: layer.forward(*big),
            ValueError,
            "max_local_tokens",
        ),
        (
            "out dtype",
            lambda: layer.forward(x, tw, ids, out=x.float()),
            ValueError,
            "out",
        ),
        (
            "forward tail",
            lambda: layer.forward(x, tw, ids, tail=object()),
            ValueError,
            "tail",
        ),
        ("prepare tail", lambda: layer.prepare(1, tail=True), ValueError, "tail"),
    ]
    failures = []
    for name, fn, exc, text in cases:
        try:
            made = fn()
        except exc as e:
            if text not in str(e):
                failures.append(f"{name}: message {str(e)!r} does not mention {text!r}")
        except Exception as e:  # noqa: BLE001
            failures.append(f"{name}: raised {type(e).__name__}: {e}")
        else:
            if isinstance(made, mod.MegaMoeTPGfx942):
                made.close()
            failures.append(f"{name}: no error")
    return failures


def test_rejected_arguments(pool):
    failures = pool.run("errors")[0]
    assert not failures, "\n".join(failures)
    # the rejected set_weights calls left the layers' weights in place
    for shape in ("tp4", "ds_layer_tp4"):
        rows = _member_rows(pool.run("check", shape=shape, tokens=[8]), shape)
        _assert_verified(rows)


# --- 2.10 the path checks themselves (CPU only) -----------------------------------------------------------------
# Why: the benchmark does not check paths, and the tests above only see the paths this code takes (a known Gate/Up
# kernel, one communication segment at the end, the shared expert's steps); checks that accepted anything would pass
# them all. Their verdicts on fused communication kernels, on the shared expert's steps and on broken paths (no /
# several / misplaced all-reduces, no / an unknown Gate/Up), and what _got reads off a path for the rules (the tier
# family, the fused kernels in order), are pinned here.
def test_path_checks():
    qwen_decode = "a8w4_gateup_decode>a8w4_down_decode"
    qwen_prefill = f"moe_sorting_opus>a8w4_row_quant_fp8>{PF}>a8w4_row_quant_fp8>a8w4_down_prefill_bm64>sorted_sum"
    shared_gemms = "shared_fold_gemm_gateup>shared_fold_mid>shared_fold_gemm_down"
    ds_mixed = f"{MIX}>a8w4_down_decode_mixed>shared_mixed"
    ds_side = (
        f"a8w4_row_quant_decode>{PQ}>shared_fork>{shared_gemms}>a8w4_row_quant_decode>shared_join>"
        "a8w4_down_decode_pq_shared"
    )
    ds_prefill = f"a8w4_stream_prep>{shared_gemms}>{PF}>a8w4_row_quant_fp8>a8w4_down_prefill_bm64>sorted_sum"
    fused = "a8w4_gateup_decode>a8w4_down_decode_tp"
    stream_fused = f"a8w4_stream_prep>{ST16}>a8w4_row_quant_fp8>a8w4_down_stream_bm16>a8w4_tp_reduce"
    cases = [  # path, comm_kind, _known_path, has_shared
        (f"{qwen_decode}>{CA}", CA, True, False),
        (f"{qwen_prefill}>{RCCL}", RCCL, True, False),
        (f"{ds_mixed}>{CA}", CA, True, True),
        (f"{ds_side}>{CA}", CA, True, True),
        (f"{ds_prefill}>{RCCL}", RCCL, True, True),
        (fused, FUSED_COMM, True, False),
        (stream_fused, FUSED_COMM, True, False),
        (f"{ds_prefill}_tp", FUSED_COMM, True, True),  # sorted_sum_tp
        (qwen_decode, None, False, False),  # no communication
        (f"{fused}>{CA}", None, False, False),  # fused and an all-reduce
        (f"{qwen_decode}>{RCCL}>{RCCL}", None, False, False),
        (f"a8w4_gateup_decode>{CA}>a8w4_down_decode", None, False, False),  # not last
        ("a8w4_gateup_decode>a8w4_down_decode_stp", None, False, False),  # no word "tp"
        (f"a8w4_down_decode>{CA}", CA, False, False),  # no Gate/Up kernel
        (f"a8w4_gateup_decode_v2>a8w4_down_decode>{CA}", CA, False, False),  # unknown
        (f"{qwen_decode}_unshared>{CA}", CA, True, False),  # no word "shared"
    ]
    wrong = [
        (p, comm_kind(p), _known_path(p), has_shared(p))
        for p, *want in cases
        if [comm_kind(p), _known_path(p), has_shared(p)] != want
    ]
    assert not wrong, wrong
    # the first Gate/Up kernel, also behind sorting / quantization / the shared expert's GEMMs
    assert gateup_tier(qwen_prefill) == gateup_tier(ds_prefill) == PF
    assert gateup_tier(ds_side) == PQ and gateup_tier(fused) == DEC
    tiers = (DEC, PQ, DD, MIX, ST16, ST32, ST64, ST32Q, ST64Q, PF)
    assert all(GATEUP_KERNEL.fullmatch(t) for t in tiers), tiers
    # the tier family of each Gate/Up kernel, and what _got reads off a path
    families = ["decode"] * 4 + ["stream"] * 5 + ["prefill"]
    assert [tier_family(f"{t}>{CA}") for t in tiers] == families
    assert tier_family(f"a8w4_down_decode>{CA}") is None
    assert _got(fused) == ("decode", ("a8w4_down_decode_tp",))
    assert _got(stream_fused) == ("stream", ("a8w4_tp_reduce",))
    assert _got(f"{ds_prefill}_tp") == ("prefill", ("sorted_sum_tp",))
    assert _got(f"{qwen_prefill}>{RCCL}") == ("prefill", ())


# --- 2.11 real shared experts: DeepSeek-V4.1-Flash layers 2 and 37, TP4 ------------------------------------------
# Why: the basic tests and the benchmark grade random per-row FP8 weights against a reference with this op's own
# quantization. Here the official FP8 shared experts with E8M0 scales of 32x32 blocks, sliced for TP4 along I (rank r:
# w1 / w3 rows and w2 columns [576 r, 576 r + 576)), run through the whole layer -- every rank's slice, then the
# all-reduce -- on inputs N(0, 1) and N(0, 1) with 4 outlier channels times 50 (M 64, seeds 731-733, SwiGLU limit 10;
# 8 routed experts with routing weight 0, so the output is the shared expert's). The relative L2 error against the FP32
# expert on the same block weights (x and the intermediate not quantized; the ranks' terms summed) is at most 1.5
# times that of the model's own quantization (x and the intermediate in FP8 with one UE8M0 scale per 32, as
# DeepSeek-V4.1 runs it), as op_tests/test_flydsl_moe_a8w4.py grades rank 0's slice alone on one GPU. Reads the
# checkpoint at AITER_MEGA_MOE_TP_DSV41_DIR (default /models/DeepSeek-V4.1-Flash-1017-partial); skipped without it.
DSV41_DIR = os.environ.get(
    "AITER_MEGA_MOE_TP_DSV41_DIR", "/models/DeepSeek-V4.1-Flash-1017-partial"
)
DSV41_LAYERS = ("layers.2", "layers.37")
DSV41_TOKENS, DSV41_EXPERTS, DSV41_TOPK = 64, 8, 2


def _dsv41_files(layer):
    """{tensor name: safetensors file} of a layer's shared expert in DSV41_DIR (pytest.skip without them)."""
    index = Path(DSV41_DIR) / "model.safetensors.index.json"
    if not index.exists():
        pytest.skip(f"{index} not found (DeepSeek-V4.1-Flash checkpoint)")
    weight_map = json.loads(index.read_text())["weight_map"]
    names = [
        f"{layer}.ffn.shared_experts.{m}.{k}"
        for m in ("w1", "w3", "w2")
        for k in ("weight", "scale")
    ]
    files = {n: weight_map.get(n) for n in names}
    missing = [
        n for n, f in files.items() if f is None or not (Path(DSV41_DIR) / f).exists()
    ]
    if missing:
        pytest.skip(f"{DSV41_DIR}: missing {missing}")
    return {n: str(Path(DSV41_DIR) / f) for n, f in files.items()}


def _dsv41_slice(files, layer, rank, world, inter):
    """This rank's TP slice of a layer's official shared expert on the CPU: (shared_w1 [2I, H] = w1 rows then w3 rows,
    its E8M0 [2I/32, H/32] block scales, shared_w2 [H, I], [H/32, I/32])."""
    from safetensors import safe_open

    out = {}
    for name, path in files.items():
        block = 32 if name.endswith(".scale") else 1  # a scale covers 32 rows / columns
        down = ".w2." in name  # w2 [H, I]: sliced along its columns
        with safe_open(path, "pt", device="cpu") as f:
            t = f.get_slice(name)
            assert t.get_shape()[int(down)] * block == world * inter, (
                name,
                t.get_shape(),
            )
            part = slice(rank * inter // block, (rank + 1) * inter // block)
            out[name] = (t[:, part] if down else t[part]).contiguous()
    p = f"{layer}.ffn.shared_experts."
    return (
        torch.cat([out[p + "w1.weight"], out[p + "w3.weight"]]),
        torch.cat([out[p + "w1.scale"], out[p + "w3.scale"]]),
        out[p + "w2.weight"],
        out[p + "w2.scale"],
    )


def _rel_l2(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


def _quant_1x32(t):
    """The model's activation quantization: FP8 E4M3FN with one UE8M0 scale per 32 elements, 2**ceil(log2(amax /
    448)) (exact from the binary exponent), RNE; dequantized, float32."""
    rows, cols = t.shape
    b = t.float().view(rows, cols // 32, 32)
    amax = b.abs().amax(dim=-1, keepdim=True).double()
    m, e = torch.frexp(
        torch.where(amax > 0, amax, torch.full_like(amax, FP8_OCP_MAX)) / FP8_OCP_MAX
    )
    scale = torch.exp2((e - (m == 0.5).to(e.dtype)).double()).float()
    return ((b / scale).to(torch.float8_e4m3fn).float() * scale).view(rows, cols)


def _shared_fp32(x, w1, w2, limit, quant=None):
    """A shared expert slice in float32 on dequantized weights; ``quant`` quantizes x and the intermediate (None:
    not)."""
    inter = w1.shape[0] // 2
    xa = x.float() if quant is None else quant(x)
    h = xa @ w1.T
    gate, up = h[:, :inter].clamp(max=limit), h[:, inter:].clamp(-limit, limit)
    mid = torch.nn.functional.silu(gate) * up
    return (mid if quant is None else quant(mid)) @ w2.T


def _job_real_shared(state, layer, files):
    from aiter.ops.flydsl.mega_moe_tp_gfx942 import MegaMoeTPGfx942

    shape = "ds_layer_tp4"
    s, dev, rank = SHAPES[shape], state.device, state.rank
    group, cpu = state.tp[s["world"]]
    E, topk, M, limit = DSV41_EXPERTS, DSV41_TOPK, DSV41_TOKENS, s["limit"]
    shared = tuple(
        t.to(dev) for t in _dsv41_slice(files, layer, rank, s["world"], s["I"])
    )
    w1, w2 = dequant_fp8(*shared[:2]), dequant_fp8(*shared[2:])
    raw = make_weights(E, s["H"], s["I"], seed=730 + rank, device=dev)
    tp = MegaMoeTPGfx942(
        make_config(shape, rank, experts=E, topk=topk),
        **to_megamoe_layout(raw),
        **shared_kwargs(shared),
        group=group,
        device=dev,
        cpu_group=cpu,
    )
    ids = torch.arange(topk + 1, dtype=torch.int32, device=dev).repeat(M, 1)
    ids[:, -1] = E
    weight = torch.zeros((M, topk + 1), dtype=torch.float32, device=dev)
    weight[:, -1] = 1.0
    rows = []
    try:
        for kind, seed in itertools.product(("gauss", "outliers"), range(3)):
            gen = torch.Generator(device=dev).manual_seed(731 + seed)
            x = torch.randn((M, s["H"]), generator=gen, device=dev)
            if kind == "outliers":
                channels = torch.randperm(s["H"], generator=gen, device=dev)[:4]
                x[:, channels] *= 50
            x = x.to(torch.bfloat16)
            dist.broadcast(x, src=0, group=group)
            y = tp.forward(x, weight, ids)
            path = ">".join(tp.last_path)
            exact = _shared_fp32(x, w1, w2, limit)
            model = _shared_fp32(x, w1, w2, limit, _quant_1x32)
            for t in (exact, model):
                dist.all_reduce(t, group=group)
            rows.append(
                {
                    "kind": kind,
                    "seed": seed,
                    "path": path,
                    "ours": _rel_l2(y, exact),
                    "model": _rel_l2(model, exact),
                    "identical": _identical(y, group),
                }
            )
    finally:
        tp.close()
    return rows


@pytest.mark.parametrize("layer", DSV41_LAYERS)
def test_real_shared_experts_tp4(pool, layer):
    pytest.importorskip("safetensors")
    files = _dsv41_files(layer)
    results = pool.run("real_shared", layer=layer, files=files)
    for rank, rows in enumerate(results):
        assert len(rows) == 6, rows
        for r in rows:
            if rank == 0:
                print(
                    f"{layer} {r['kind']} seed {r['seed']}: relative L2 ours {r['ours']:.4e}, model "
                    f"{r['model']:.4e}, ours / model {r['ours'] / r['model']:.3f}"
                )
            assert r["identical"] and has_shared(r["path"]), (rank, r)
            assert comm_kind(r["path"]) is not None, (rank, r)
            assert r["ours"] <= 1.5 * r["model"], (rank, r)


# --- 2.12 this layer's dispatch boundaries ----------------------------------------------------------------------
# Why: the benchmark and the basic tests take M in powers of two (and 48), and no boundary of this layer's dispatch
# lies between two of them on both sides. Here every M where the rules (_want) change below BOUNDARY_MAX_M runs on
# both sides (M - 1 and M) against the FP32 reference and the rules: the op's decode tier limit (DECODE_TIER_MAX_M),
# the fused decode's limits (DECODE_TP_MAX_M, DECODE_TP_PREQUANT_MIN_M; DeepSeek-V4.1's mixed decode ends at an odd M,
# its exchange deferred but for the last token), sum_tp's rows (MID_WORLDS, MID_MAX_M, the workspace's mid_m),
# tp_reduce and the sum streamed out of the Down (FUSED_MIN_M, FUSED_MIN_BYTES, STREAM_SPEC, STREAM_TIER_SPEC), TP2's
# token chunks (CHUNK_SPEC) and the op's tier boundaries where the fused kernels change (the streaming block size
# aside: the op's dispatch, op_tests/test_flydsl_moe_a8w4.py). The boundaries come from the modules' constants, so
# changing a limit moves the cases with it.
BOUNDARY_MAX_M = {"tp2": 8192, "tp4": 4096, "ds_layer_tp4": 2048}


def _boundaries(layer, hi, dp=False):
    """The batch sizes 2..hi where the rules (_want) change, the streaming block size aside (dp: M_r, of world * M_r
    rows)."""
    world = layer.cfg.world_size

    def rule(m):
        tier, kernels = _want(layer, world * m if dp else m, dp)
        return tier, tuple(re.sub(r"_bm\d+", "", k) for k in kernels)

    found, prev = [], rule(1)
    for m in range(2, hi + 1):
        cur = rule(m)
        if cur != prev:
            found.append(m)
        prev = cur
    return found


def _job_boundaries(state, shape):
    if not state.member(shape):
        return None
    layer = state.get(shape)[0]
    bounds = _boundaries(layer, BOUNDARY_MAX_M[shape])
    return _job_check(state, shape, sorted({m for b in bounds for m in (b - 1, b)}))


@pytest.mark.parametrize("shape", list(BOUNDARY_MAX_M))
def test_dispatch_boundaries(pool, shape):
    rows = _member_rows(pool.run("boundaries", shape=shape), shape)
    assert len({r["M"] for r in rows}) >= 4, rows
    _assert_verified(rows)
    _assert_paths(rows, SHAPES[shape]["shared"])


# --- 2.13 waits on peers: a late rank, a rank that skips a call, reset(), prepare()'s retry ----------------------
# Why: the benchmark and the basic tests start every rank's fused kernels together and never time out. Here each fused
# kernel -- the sum in the Down decode kernel (decode_tp; TP4 8), sum_tp (DeepSeek-V4.1 TP4 64), tp_reduce (TP4 256),
# the sum streamed out of the streaming Down (TP4 1024) and of the prefill Down (TP2 4096, below CHUNK_SPEC's token
# chunks; TP2 8192 in token chunks with the one-shot SDMA sum, whose queue waits for the peer) -- waits for a rank
# that starts 0.5 s late (right sums, no error bits); with the wait bound cut to 50 ms, for a rank that skips the
# call: the others give up within the bound with their kernel's error bit (_timeout_bit), check_errors() raises once
# and clears it, the skipping rank's call after that is right or has its error bit too (not after sum_tp: an owner
# that gave up still publishes its sum, which the late rank reads without waiting -- sum_tp rule 3), and reset()
# (recreating the SDMA queues) restores right sums. prepare() resets every rank and warms up again when one rank's
# watchdog reports an error, and raises on every rank when it reports one again.
PEER_WAIT_CASES = (
    ("tp4", 8),
    ("ds_layer_tp4", 64),
    ("tp4", 256),
    ("tp4", 1024),
    ("tp2", 4096),
    ("tp2", 8192),
)


def _timeout_bit(kernels):
    """The error bit (ERR_TIMEOUT) of a wait that gave up in these fused kernels: decode_tp's, sum_tp's, else
    tp_reduce's (down_tp sets tp_reduce's)."""
    from aiter.ops.flydsl.kernels.mega_moe_tp_gfx942 import decode_tp, sum_tp, tp_reduce

    words = {w for k in kernels for w in k.split("_")}
    if "decode" in words:
        return decode_tp.ERR_TIMEOUT
    return sum_tp.ERR_TIMEOUT if "sum" in words else tp_reduce.ERR_TIMEOUT


def _job_peer_wait(state, shape, M):
    from aiter.ops.flydsl import mega_moe_tp_gfx942 as mod
    from aiter.ops.flydsl.kernels.mega_moe_tp_gfx942 import sum_tp

    if not state.member(shape):
        return None
    layer, raw, shared = state.get(shape)
    W, dev = SHAPES[shape]["world"], state.device
    cpu = state.tp[W][1]
    laggard = state.rank == W - 1
    want = _want(layer, M)

    def verified(step, g):
        inputs = state.inputs(shape, M, g)
        y = layer.forward(*inputs)
        path = ">".join(layer.last_path)
        res = _verify(state, shape, raw, shared, inputs, y)
        return dict(step=step, M=M, path=path, want=want, got=_got(path), **res)

    def raised(fn):
        try:
            fn()
        except RuntimeError as e:
            return str(e)
        return None

    rows = [verified("warm", 0)]
    res = {"want_bit": _timeout_bit(want[1])}
    res["late_call_checked"] = res["want_bit"] != sum_tp.ERR_TIMEOUT
    # a rank 0.5 s late, within the wait bound
    inputs = state.inputs(shape, M, 1)
    torch.cuda.synchronize(dev)
    dist.barrier(group=cpu)
    if laggard:
        time.sleep(0.5)
    y = layer.forward(*inputs)
    path = ">".join(layer.last_path)
    res_late = _verify(state, shape, raw, shared, inputs, y)
    rows.append(
        dict(step="late", M=M, path=path, want=want, got=_got(path), **res_late)
    )
    res["late_bits"] = layer.poll_errors()
    # a rank that skips the call (wait bound 50 ms), then calls after the others gave up
    inputs = state.inputs(shape, M, 2)
    ref = _group_reference(state, shape, raw, shared, inputs)
    torch.cuda.synchronize(dev)
    dist.barrier(group=cpu)
    saved = mod.WAIT_S, mod.FIRST_WAIT_S
    mod.WAIT_S = mod.FIRST_WAIT_S = 0.05
    try:
        began = time.perf_counter()
        if not laggard:
            layer.forward(*inputs)
        torch.cuda.synchronize(dev)
        res["took"] = time.perf_counter() - began
        res["bits"] = layer.poll_errors()
        res["raised"] = raised(layer.check_errors)
        res["cleared"] = layer.poll_errors()
        dist.barrier(group=cpu)
        if laggard:
            y = layer.forward(*inputs)
            res["skip_ok"] = check(y, ref)["ok"]
            res["skip_bits"] = layer.poll_errors()
            res["skip_raised"] = raised(layer.check_errors)
    finally:
        mod.WAIT_S, mod.FIRST_WAIT_S = saved
    layer.reset()
    rows += [verified("reset", g) for g in (0, 3)]
    res["reset_bits"] = layer.poll_errors()
    # prepare(): one rank's watchdog reports an error (the warmup itself runs clean: a real sticky bit would make that
    # rank's waits give up early) once -> every rank resets and warms up again; twice -> RuntimeError on every rank
    local = -(-M // W)

    def failing(times):
        left = [times]

        def poll():
            left[0] -= 1
            return 1 if left[0] >= 0 else type(layer).poll_errors(layer)

        return poll

    for name, times in (("retry", 1), ("stuck", 2)):
        if laggard:
            layer.poll_errors = failing(times)
        try:
            res[name] = raised(lambda: layer.prepare([local]))
        finally:
            if laggard:
                del layer.poll_errors
        res[f"{name}_bits"] = layer.poll_errors()
    layer.reset()
    rows.append(verified("after prepare", 1))
    res["final_bits"] = layer.poll_errors()
    return dict(res, rows=rows)


@pytest.mark.parametrize(
    "shape,M", PEER_WAIT_CASES, ids=[f"{s}_m{m}" for s, m in PEER_WAIT_CASES]
)
def test_peer_waits_and_timeouts(pool, shape, M):
    W = SHAPES[shape]["world"]
    for rank, res in enumerate(pool.run("peer_wait", shape=shape, M=M)):
        if rank >= W:
            assert res is None
            continue
        rows = [dict(r, rank=rank) for r in res["rows"]]
        _assert_verified(rows)
        _assert_paths(rows, SHAPES[shape]["shared"])
        assert rows[0]["want"][1], f"{shape} M={M} fuses no communication: {rows[0]}"
        assert res["late_bits"] == 0, f"rank {rank}: error bits after a late peer {res}"
        if rank == W - 1:  # skipped; its late call is right or flagged (not sum_tp's)
            assert res["bits"] == 0 and res["raised"] is None, res
            assert (
                res["skip_ok"] or res["skip_bits"] or not res["late_call_checked"]
            ), res
            assert (res["skip_raised"] is not None) == bool(res["skip_bits"]), res
        else:
            assert res["bits"] == res["want_bit"] and res["took"] < 5.0, res
            assert res["raised"] and "gave up" in res["raised"], res
        assert res["cleared"] == res["reset_bits"] == 0, res
        assert res["retry"] is None and res["retry_bits"] == res["stuck_bits"] == 0, res
        assert res["stuck"] and "timed out" in res["stuck"], res
        assert res["final_bits"] == 0, res


# --- 2.14 TP2's token chunks ----------------------------------------------------------------------------------------
# Why: the benchmark takes TP2's token chunks (CHUNK_SPEC) at multiples of 8192 rows only and always chunked; 2.12
# tests the first chunked M. Here M 8192 and 9999 (its split rounded to a tile: chunks of 7792 and 2207 tokens; only
# the first chunk's Gate/Up persistent, moe_a8w4._prefill_chunks) and 32768 (both chunks' Gate/Up persistent) take
# the rules' path (one one-shot Down per chunk, then tp_reduce) with right sums, and each is bitwise the same as the
# path without chunks (CHUNK_DOWN off: one prefill Down whose owners sum), as itself again after that path (the
# modes share down_tp's flags, epochs and block counters) and after reset() (the SDMA queues recreated), with no
# error bits.
CHUNK_TOKENS = (8192, 9999, 32768)


def _job_chunks(state):
    from aiter.ops.flydsl import mega_moe_tp_gfx942 as mod

    shape = "tp2"
    if not state.member(shape):
        return None
    layer, raw, shared = state.get(shape)
    rows = []
    for M in CHUNK_TOKENS:
        inputs = state.inputs(shape, M, 1)
        want = _want(layer, M)
        y = layer.forward(*inputs).clone()
        path = ">".join(layer.last_path)
        saved, mod.CHUNK_DOWN = mod.CHUNK_DOWN, False
        try:
            plain = layer.forward(*inputs).clone()
            plain_path = ">".join(layer.last_path)
        finally:
            mod.CHUNK_DOWN = saved
        again = layer.forward(*inputs).clone()
        layer.reset()
        after = layer.forward(*inputs)
        rows.append(
            dict(
                M=M,
                path=path,
                want=want,
                got=_got(path),
                plain=_got(plain_path),
                same=all(torch.equal(y, t) for t in (plain, again, after)),
                bits=layer.poll_errors(),
                **_verify(state, shape, raw, shared, inputs, y),
            )
        )
    return rows


def test_tp2_token_chunks(pool):
    rows = _member_rows(pool.run("chunks"), "tp2")
    _assert_verified(rows)
    _assert_paths(rows, SHAPES["tp2"]["shared"])
    for r in rows:
        assert len(r["got"][1]) > len(r["plain"][1]) == 2, f"not chunked: {r}"
        assert r["same"] and r["bits"] == 0, r


# --- 2.15 the shared expert's decode modes ------------------------------------------------------------------------
# Why: a decode batch with a shared expert takes one of three modes (moe_a8w4._moe_shared): the mixed decode (routed +
# shared in two kernels), in a TP layer past its work limit the mixed Gate/Up, the intermediate quantized per row and
# the slot-pair Down that computes the shared expert in one more wave (pair, up to DECODE_SHARED_PAIR_TP_MAX_M
# tokens), else the shared expert folded into the slot-pair Down with its GEMMs on a side stream (fold). Pair and fold
# launch the same Down kernel names, so the rules (_want), the basic tests and 2.12's boundaries do not tell them
# apart, and the benchmark only times them. Here the batches of _shared_mode_tokens -- every M on both sides of a
# mode change on the layer's decode tier (_shared_mode, from the op's rules and the layer's DECODE_TIER_MAX_M; with
# DeepSeek-V4.1 TP4's limit at 6: 3 / 4, its MTP layer 6, all mixed) and the last M of a mode that
# changes nowhere on it (a tier of one mode) -- run on Gaussian routing and on routing with a padding token (-1
# everywhere: output 0), a masked first route (its shared expert dropped too), a masked shared column and masked
# middle routes, against the FP32 reference and the rules; its steps must be the mode's (SHARED_MODE_STEPS: mixed and
# pair without the side stream, only pair with the row quantization, fold with it), and the modes run must be the
# ones the rules give the tier (no mode is required: a lower tier limit leaves fewer).
SHARED_MODE_SHAPES = ("ds_layer_tp4", "mtp_layer_tp4")
# mode -> (steps the path has, steps it has not)
SHARED_MODE_STEPS = {
    "mixed": ((MIX, "shared_mixed"), ("shared_fork", "a8w4_row_quant_decode")),
    "pair": (
        (MIX, "a8w4_row_quant_decode", "shared_mixed"),
        ("shared_fork", "shared_fold_gemm_gateup", "shared_fold_gemm_down"),
    ),
    "fold": (
        ("shared_fork", "shared_fold_gemm_gateup", "shared_fold_gemm_down"),
        (MIX, "shared_mixed"),
    ),
}


def _shared_mode(layer, M):
    """The mode the op's rules (moe_a8w4._moe_shared) give an M-row decode batch of a layer with a shared expert:
    "mixed", "pair" or "fold"."""
    from aiter.ops.flydsl import moe_a8w4 as op

    w, topk, tiles = layer._weights, layer.cfg.topk, (None,) * 3
    dmax = layer._decode_tier_max_m()
    if op._mixed_decode(M, w, topk, tiles, dmax):
        return "mixed"
    hooks = op._TPHooks(decode_down=layer._decode_fuses(M) or None, decode_max_m=dmax)
    if op._mixed_pair_decode(M, w, topk, tiles, hooks):
        return "pair"
    return "fold"


def _shared_mode_tokens(layer, dp=False):
    """The batch sizes (dp: M_r, of world * M_r rows) to run on the decode tier, each with the mode _shared_mode
    gives it -- both sides of each change of mode, and the last batch of a mode that changes nowhere (a tier of one
    mode), so that every mode of the tier runs -- and the modes it gives the whole tier: ({M: mode}, modes).
    """
    per = layer.cfg.world_size if dp else 1
    last = layer._decode_tier_max_m() // per
    modes = {m: _shared_mode(layer, m * per) for m in range(1, last + 1)}
    tokens = {
        m for i in range(2, last + 1) if modes[i] != modes[i - 1] for m in (i - 1, i)
    }
    for mode in set(modes.values()) - {modes[m] for m in tokens}:
        tokens.add(max(m for m, got in modes.items() if got == mode))
    return {m: modes[m] for m in sorted(tokens)}, sorted(set(modes.values()))


def _pad_routing(ids):
    """A copy of ids with the last token padding, the first one's first route, the middle one's shared column (the
    last) and the second one's middle routes masked (-1)."""
    ids = ids.clone()
    M = ids.shape[0]
    ids[0, 0] = -1
    ids[M // 2, -1] = -1
    if M > 2:
        ids[1, 2:4] = -1
    ids[-1] = -1
    return ids


def _job_shared_modes(state, shape):
    if not state.member(shape):
        return None
    layer, raw, shared = state.get(shape)
    tokens, tier_modes = _shared_mode_tokens(layer)
    rows = []
    for M, mode in tokens.items():
        x, tw, ids = state.inputs(shape, M, 2)
        for padded in (False, True):
            inputs = (x, tw, _pad_routing(ids) if padded else ids)
            y = layer.forward(*inputs)
            path = ">".join(layer.last_path)
            rows.append(
                dict(
                    M=M,
                    padded=padded,
                    mode=mode,
                    tier_modes=tier_modes,
                    path=path,
                    want=_want(layer, M),
                    got=_got(path),
                    pad_zero=not padded or bool((y[-1] == 0).all()),
                    **_verify(state, shape, raw, shared, inputs, y),
                )
            )
    return rows


def _assert_tier_modes(rows):
    """Rows ran, and their modes are the ones the rules give the decode tier (_shared_mode_tokens), every one."""
    tiers = {tuple(r["tier_modes"]) for r in rows}
    assert len(tiers) == 1, f"no rows, or the ranks' tiers differ: {tiers}"
    (tier,) = tiers
    ran = {r["mode"] for r in rows}
    assert ran == set(tier), f"modes run {sorted(ran)}, the tier's {tier}:\n{rows}"


def _assert_mode_steps(rows):
    """Every row's path has its mode's steps (SHARED_MODE_STEPS) and its padding rows are 0."""
    bad = []
    for r in rows:
        steps = set(r["path"].split(">"))
        need, never = SHARED_MODE_STEPS[r["mode"]]
        if not (set(need) <= steps and not steps & set(never) and r["pad_zero"]):
            bad.append(r)
    assert not bad, "steps off the mode:\n" + "\n".join(map(str, bad))


@pytest.mark.parametrize("shape", SHARED_MODE_SHAPES)
def test_shared_decode_modes(pool, shape):
    rows = _member_rows(pool.run("shared_modes", shape=shape), shape)
    _assert_tier_modes(rows)
    _assert_verified(rows)
    _assert_paths(rows, True)
    _assert_mode_steps(rows)


# --- 2.16 this layer's kernel options -----------------------------------------------------------------------------
# Why: the TP layer gives the op kernel options through its hooks that change no kernel name: the streaming Down's
# delta dwords issued two block pairs ahead (STREAM_DOWN_PIPE) and its slim LDS of 32-row shared blocks (SLIM;
# DeepSeek-V4.1 K 576, Qwen TP2 K 320), the prefill Down_tp's column widths and prologue (DOWN_TUNE's CW / PG), the
# folded shared expert's GEMM tiles (SHARED_GEMM) and Qwen TP4's zero padding skipped (UNPAD_I: I 160 of 192). The basic tests and the benchmark check only the tolerance and
# the kernel names, and none of these tables' first batches lies between two of their M on both sides. Here each M
# runs twice on the same inputs, with the options (each launcher's option recorded: _option_probes) and with all of
# them off (_options_off, the kernels without them): the options where the tables give them (OPTION_TOKENS) and on
# both sides of each table's first batch (_option_edges), none off, the same bits off (the padded intermediate's
# zeros add nothing to the decode Down; DeepSeek-V4.1's streaming Down writes route rows, OPTION_ROUTES; the atomic
# streaming Down of Qwen TP2 / TP4 adds in a varying order: within the tolerance there, Qwen TP2's SLIM at K 320
# included), both against the FP32 reference, no error bits; I % 64 == 0 never skips padding; the single-GPU op
# (OPTION_SINGLE) takes none of them.
OPTION_TOKENS = {
    # M -> options besides the padding's: the op's streaming Down with sum_tp (bm16, bm32), the summed streaming Down
    # (bm32) and the prefill Down_tp
    "ds_layer_tp4": {
        256: {"pipe"},
        1024: {"pipe", "slim"},
        1280: {"pipe", "slim"},
        1600: {"cw", "pg"},
    },
    "tp2": {1024: {"slim"}},
    # the decode tier, the streaming tier from bm16 (the op's atomic Down) to bm64; bm32 (640): the light Gate/Up and
    # a8w4_row_quant_fp8 (STREAM_UNPAD_QUANT_MIN_BM)
    "tp4": dict.fromkeys((*range(1, 11), 16, 512, 640, 1536), frozenset()),
}
# the shapes whose streaming Down writes route rows (the layer's STREAM_ROUTES_MIN_I): the same bits off at every tier
OPTION_ROUTES = ("ds_layer_tp4",)
OPTION_SINGLE = {"ds_layer_tp4": (1280, 16384), "tp4": (8, 256), "tp2": (1024,)}
PAD_MARKS = ("unpad", "k_real")


def _option_probes(marks):
    """A context in which the launchers and helpers that take the hooks' options add to ``marks`` the ones a forward
    takes: "pipe", "slim" (as compiled: shared 32-row blocks), "cw", "pg", f"sg{N}" (SHARED_GEMM's tile for a GEMM of
    N columns), f"unpad{I}" and f"k_real{I}"."""
    import contextlib

    from aiter.ops.flydsl import moe_a8w4 as op
    from aiter.ops.flydsl.kernels.mega_moe_tp_gfx942 import decode_tp, down_tp

    real = {
        (op, "_stream_down_kernel"): op._stream_down_kernel,
        (down_tp, "compile_down_stream_tp"): down_tp.compile_down_stream_tp,
        (down_tp, "compile_down_tp"): down_tp.compile_down_tp,
        (decode_tp, "compile_down_decode_tp"): decode_tp.compile_down_decode_tp,
        (op, "_shared_gemm"): op._shared_gemm,
        (op, "_unpad_inter"): op._unpad_inter,
    }

    def note(pipe=False, slim=False, k_real=None):
        marks.update(
            [m for m, on in (("pipe", pipe), ("slim", slim)) if on]
            + ([f"k_real{k_real}"] if k_real else [])
        )

    def stream_down(N, K, topk, block_m, *a, **kw):
        note(
            kw.get("pipe", False),
            kw.get("slim", False)
            and block_m == 32
            and op._stream_down_shared(N, K, block_m),
            kw.get("k_real"),
        )
        return real[op, "_stream_down_kernel"](N, K, topk, block_m, *a, **kw)

    def stream_down_tp(**kw):
        # slim: activations from LDS where the shared blocks of 32 would hold them in VGPRs otherwise
        lds = (
            bool(op.STREAM_DOWN_LDS_ACTS) and kw["BLOCK_M"] == 32 and kw["K"] % 256 == 0
        )
        note(kw.get("PIPE"), kw["LDS_ACTS"] and not lds, kw.get("K_REAL"))
        return real[down_tp, "compile_down_stream_tp"](**kw)

    def down_prefill_tp(**kw):
        marks.update(m for m, on in (("cw", kw["tp"].CW), ("pg", kw["tp"].PG)) if on)
        return real[down_tp, "compile_down_tp"](**kw)

    def down_decode_tp(**kw):
        note(k_real=kw.get("K_REAL"))
        return real[decode_tp, "compile_down_decode_tp"](**kw)

    def shared_gemm(xq, wq, x_scale, w_scale, out, chunk=None, pick=None):
        if pick is not None and pick(xq.shape[0], wq.shape[0], xq.shape[1]):
            marks.add(f"sg{wq.shape[0]}")
        return real[op, "_shared_gemm"](xq, wq, x_scale, w_scale, out, chunk, pick)

    def unpad(weight, hooks):
        inter = real[op, "_unpad_inter"](weight, hooks)
        if inter is not None:
            marks.add(f"unpad{inter}")
        return inter

    probes = (stream_down, stream_down_tp, down_prefill_tp, down_decode_tp)
    probes += (shared_gemm, unpad)

    @contextlib.contextmanager
    def ctx():
        try:
            for (mod, name), probe in zip(real, probes):
                setattr(mod, name, probe)
            yield marks
        finally:
            for (mod, name), fn in real.items():
                setattr(mod, name, fn)

    return ctx()


def _options_off():
    """A context with the layer's options of _option_probes off: STREAM_DOWN_PIPE, STREAM_DOWN_SLIM, UNPAD_I,
    DOWN_TUNE's CW and PG, DOWN_TUNE_DP and SHARED_GEMM."""
    import contextlib

    from aiter.ops.flydsl import mega_moe_tp_gfx942 as mod

    names = ("STREAM_DOWN_PIPE", "STREAM_DOWN_SLIM", "UNPAD_I", "DOWN_TUNE")
    names += ("DOWN_TUNE_DP", "SHARED_GEMM")
    saved = {n: getattr(mod, n) for n in names}

    def strip(fields):
        return {k: v for k, v in fields.items() if k not in ("CW", "PG")}

    def plain(spec):
        if isinstance(spec, dict):
            return strip(spec)
        return tuple((up_to, strip(fields)) for up_to, fields in spec)

    @contextlib.contextmanager
    def ctx():
        try:
            mod.STREAM_DOWN_PIPE, mod.STREAM_DOWN_SLIM, mod.UNPAD_I = (
                set(),
                set(),
                False,
            )
            mod.DOWN_TUNE = {k: plain(v) for k, v in saved["DOWN_TUNE"].items()}
            mod.DOWN_TUNE_DP, mod.SHARED_GEMM = {}, {}
            yield
        finally:
            for n, v in saved.items():
                setattr(mod, n, v)

    return ctx()


def _ceil_div(a, b):
    return -(-a // b)


def _option_edges(layer, dp=False):
    """(option, M without it, M with it; dp: M_r) at the first batch of each entry of SHARED_GEMM for this layer's
    GEMMs and, dp, where DOWN_TUNE_DP's PG changes."""
    from aiter.ops.flydsl import mega_moe_tp_gfx942 as mod

    w, cfg = layer._weights, layer.cfg
    per = cfg.world_size if dp else 1
    edges = []
    for wq in (w.shared_w1, w.shared_w2) if layer._shared else ():
        for m, _ in mod.SHARED_GEMM.get(tuple(wq.shape), ()):
            first = _ceil_div(m, per)
            edges.append((f"sg{wq.shape[0]}", first - 1, first))
    spec = mod.DOWN_TUNE_DP.get((cfg.world_size, w.hidden), ()) if dp else ()
    for (up_to, a), (_, b) in itertools.pairwise(spec):
        if bool(a.get("PG")) != bool(b.get("PG")):
            last = up_to // per
            edges.append(
                ("pg", last, last + 1) if b.get("PG") else ("pg", last + 1, last)
            )
    return edges


def _job_tp_options(state, shape):
    from aiter.ops.flydsl import moe_a8w4 as op

    if not state.member(shape):
        return None
    layer, raw, shared = state.get(shape)
    group, w = state.tp[SHAPES[shape]["world"]][0], layer._weights
    edges = _option_edges(layer)
    tokens = set(OPTION_TOKENS[shape]) | {m for _, a, b in edges for m in (a, b)}
    rows = [{"kind": "edges", "edges": edges}]
    for M in sorted(tokens):
        inputs = state.inputs(shape, M, 3)
        on, off = set(), set()
        layer._seen.clear()  # a first call's wait bound: either run may compile
        with _option_probes(on):
            y = layer.forward(*inputs).clone()
        path = ">".join(layer.last_path)
        want = _want(layer, M)
        layer._seen.clear()
        with _options_off(), _option_probes(off):
            y_off = layer.forward(*inputs)
        path_off = ">".join(layer.last_path)
        ref = _group_reference(state, shape, raw, shared, inputs)
        rows.append(
            dict(
                kind="case",
                M=M,
                path=path,
                path_off=path_off,
                want=want,
                got=_got(path),
                on=sorted(on),
                off=sorted(off),
                same=torch.equal(y, y_off),
                ok_off=check(y_off, ref)["ok"],
                identical=_identical(y, group),
                inputs_identical=all(_identical(t, group) for t in inputs),
                **check(y, ref),
            )
        )
    for M in OPTION_SINGLE.get(shape, ()):
        x, tw, ids = state.inputs(shape, M, 3)
        marks = set()
        with _option_probes(marks):
            op.flydsl_moe_a8w4_ptpc(
                x,
                w,
                tw.float().contiguous(),
                ids.int().contiguous(),
                output=torch.empty_like(x),
                swiglu_limit=layer._limit,
            )
        rows.append({"kind": "single", "M": M, "marks": sorted(marks)})
    torch.cuda.synchronize(state.device)
    padded = w.inter if w.inter < w.inter_padded else None
    rows.append({"kind": "end", "bits": layer.poll_errors(), "padded": padded})
    return rows


def _assert_options(cases, tokens, edges, padded, same_tiers):
    """The options of _job_tp_options' cases: those of ``tokens`` (the padding's aside) and of ``edges``, the
    padding's (``padded``: the real I, else none), none off; the same bits off on ``same_tiers`` (None: every tier),
    within the tolerance off."""
    by_m = {(r["rank"], r["M"]): r for r in cases}
    pads = {f"{p}{padded}" for p in PAD_MARKS} if padded else set()
    bad = []
    for r in cases:
        on = set(r["on"])
        rest = {m for m in on if not m.startswith(PAD_MARKS)}
        same = r["same"] or (same_tiers is not None and r["got"][0] not in same_tiers)
        if (
            r["off"]
            or not r["ok_off"]
            or not same
            or on - rest != pads
            or (r["M"] in tokens and rest != tokens[r["M"]])
        ):
            bad.append(r)
    for rank in sorted({r["rank"] for r in cases}):
        for opt, without, with_ in edges:
            a, b = by_m[rank, without], by_m[rank, with_]
            if opt in a["on"] or opt not in b["on"]:
                bad.append({"edge": (opt, without, with_), "rows": (a, b)})
    assert not bad, "options off the tables:\n" + "\n".join(map(str, bad))


@pytest.mark.parametrize("shape", list(OPTION_TOKENS))
def test_tp_options(pool, shape):
    rows = _member_rows(pool.run("tp_options", timeout=1800, shape=shape), shape)
    cases = [r for r in rows if r["kind"] == "case"]
    _assert_verified(cases)
    _assert_paths(cases, SHAPES[shape]["shared"])
    edges = next(r["edges"] for r in rows if r["kind"] == "edges")
    end = [r for r in rows if r["kind"] == "end"]
    padded = end[0]["padded"]
    assert all(r["bits"] == 0 for r in end), end
    assert (padded is not None) == (SHAPES[shape]["I"] % 64 != 0), end
    # Qwen's atomic streaming Down: within the tolerance only (the decode tier: the same bits)
    tiers = None if shape in OPTION_ROUTES else ("decode",)
    _assert_options(cases, OPTION_TOKENS[shape], edges, padded, tiers)
    if shape == "ds_layer_tp4":
        assert {e[0] for e in edges} == {"sg1152"}, edges
    if padded:
        # blocks of 32: the light Gate/Up and the row quantization, the fused one with the padding
        r = next(r for r in cases if r["M"] == 640)
        assert gateup_tier(r["path"]) == ST32 and gateup_tier(r["path_off"]) == ST32Q, r
        assert "a8w4_row_quant_fp8" in r["path"].split(">"), r
    single = [r for r in rows if r["kind"] == "single"]
    assert len(single) == SHAPES[shape]["world"] * len(OPTION_SINGLE[shape]), single
    assert not any(r["marks"] for r in single), single


# --- 2.17 the column widths' checks (CPU only) ----------------------------------------------------------------------
# Why: only valid column widths (DOWN_TUNE's CW) reach the kernels the other tests run. down_tp.DownTP rejects widths
# that do not tile H in NSPLIT blocks of 512 columns or that come with the one-shot Down (OS) or the copying owners
# (COPY), the gather of the one-shot Downs (TP2's token chunks) and the streaming Down_tp reject any widths.
def test_column_width_checks():
    import dataclasses

    from aiter.ops.flydsl.kernels.mega_moe_tp_gfx942 import down_tp

    spec = down_tp.DownTP(
        WORLD=4, H=5120, TOPK=7, TT=4, NSPLIT=5, NX=32, NY=16, CW=(3, 3, 2, 1, 1)
    )
    assert spec.CW == (3, 3, 2, 1, 1)
    for bad in (
        {"CW": (3, 3, 2, 2)},
        {"CW": (3, 3, 2, 1, 2)},
        {"CW": (4, 3, 2, 1, 0)},
        {"OS": 1},
        {"COPY": 1},
    ):
        with pytest.raises(AssertionError):
            dataclasses.replace(spec, **bad)
    with pytest.raises(AssertionError):
        down_tp.compile_tp_gather(
            WORLD=2, H=2560, TT=8, NSPLIT=5, OS=1, CW=(1, 1, 1, 1, 1)
        )
    with pytest.raises(AssertionError):
        down_tp.compile_down_stream_tp(
            N=5120,
            K=576,
            TOPK=6,
            BLOCK_M=32,
            E=384,
            ATOMIC=False,
            R=8,
            SHARE=True,
            PREFETCH=2,
            LDS_ACTS=False,
            W_AUX=0,
            tp=spec,
        )


# --- 2.18 the prefill Down_tp's route-row arithmetic (DownTP.RTA / XS) ----------------------------------------------
# Why: RTA (route rows rounded to BF16 to nearest, ties away) and XS (the reduce workgroups apply the route rows' row
# scales) change no kernel name, and the basic tests and the benchmark run the prefill Down_tp with STREAM_SPEC's
# fields only, against the FP32 reference's tolerance: they would pass with both off, ignored by the kernel, or with
# STREAM_SPEC_DP's XS (ag_rs only) taken by an ar layer. Per shape one prefill batch, twice with the tables' fields
# and twice with RTA / XS off (_route_rows_off), on the same inputs: the fields the Down is compiled with
# (ROUTE_ROWS: RTA and XS for Qwen, RTA alone for DeepSeek-V4.1 TP4, where XS costs one wave per SIMD; none off),
# other bits than off, both against the FP32 reference and bitwise the same on every rank and twice, the precision
# of the fields within ROUTE_ROWS_SLACK of off's, no error bits. D.16: the ag_rs mode.
ROUTE_ROWS = {
    "tp2": (4096, (1, 1)),
    "tp4": (4096, (1, 1)),
    "ds_layer_tp4": (2048, (1, 0)),
}
# calc_diff at most this factor of off's; err_ratio at most off's plus this (0.39 percentage points)
ROUTE_ROWS_SLACK = (1.05, 2.0**-8)


def _route_rows_off():
    """A context with RTA and XS dropped from STREAM_SPEC's fields and STREAM_SPEC_DP empty."""
    import contextlib

    from aiter.ops.flydsl import mega_moe_tp_gfx942 as mod

    saved = mod.STREAM_SPEC, mod.STREAM_SPEC_DP

    def plain(entry):
        if entry and isinstance(entry[0], tuple):  # pairs (largest batch, entry)
            return tuple((up_to, plain(e)) for up_to, e in entry)
        if entry and isinstance(entry[-1], dict):
            fields = {k: v for k, v in entry[-1].items() if k not in ("RTA", "XS")}
            return (*entry[:-1], fields)
        return entry

    @contextlib.contextmanager
    def ctx():
        try:
            mod.STREAM_SPEC = {k: plain(v) for k, v in saved[0].items()}
            mod.STREAM_SPEC_DP = {}
            yield
        finally:
            mod.STREAM_SPEC, mod.STREAM_SPEC_DP = saved

    return ctx()


def _route_row_runs(layer, args, ref):
    """Two calls of ``layer`` on ``args`` with the tables' fields ("on") and two with _route_rows_off ("off"): per
    variant a row (the (RTA, XS) of every prefill Down_tp compiled, the path, the check against ``ref``, the same bits
    twice, other bits than the other variant) and its first output.
    """
    import contextlib

    from aiter.ops.flydsl.kernels.mega_moe_tp_gfx942 import down_tp

    real, specs, outs, rows = down_tp.compile_down_tp, [], {}, []

    def probe(**kw):
        specs.append(kw["tp"])
        return real(**kw)

    for variant in ("on", "off"):
        specs.clear()
        layer._seen.clear()  # a first call's wait bound: either variant may compile
        down_tp.compile_down_tp = probe
        try:
            with _route_rows_off() if variant == "off" else contextlib.nullcontext():
                y = layer.forward(*args).clone()
                again = layer.forward(*args)
        finally:
            down_tp.compile_down_tp = real
        outs[variant] = y
        rows.append(
            dict(
                variant=variant,
                fields=sorted({(s.RTA, s.XS) for s in specs}),
                calls=len(specs),
                path=">".join(layer.last_path),
                repeatable=torch.equal(y, again),
                **check(y, ref),
            )
        )
    for r in rows:
        r["differs"] = not torch.equal(outs["on"], outs["off"])
        r["bits"] = layer.poll_errors()
    return rows, outs


def _assert_route_rows(rows, want, kernel):
    """_route_row_runs' rows: every call compiles its prefill Down_tp (``kernel``) with ``want`` (RTA, XS) on and with
    neither off; the same bits twice, other bits on than off, on's precision within ROUTE_ROWS_SLACK of off's, no
    error bits."""
    by = {(r["rank"], r.get("case"), r["variant"]): r for r in rows}
    bad = []
    for (rank, case, variant), r in by.items():
        off = by[rank, case, "off"]
        if not (
            r["fields"] == [want if variant == "on" else (0, 0)]
            and r["calls"] >= 2  # one Down_tp compile (cached) per call at least
            and any(re.fullmatch(kernel, k) for k in r["path"].split(">"))
            and r["repeatable"]
            and r["differs"]
            and r["bits"] == 0
            and r["calc_diff"] <= off["calc_diff"] * ROUTE_ROWS_SLACK[0]
            and r["err_ratio"] <= off["err_ratio"] + ROUTE_ROWS_SLACK[1]
        ):
            bad.append(r)
    assert not bad, "route-row arithmetic off the tables:\n" + "\n".join(map(str, bad))


def _job_route_rows(state, shape):
    if not state.member(shape):
        return None
    layer, raw, shared = state.get(shape)
    inputs = state.inputs(shape, ROUTE_ROWS[shape][0], 1)
    ref = _group_reference(state, shape, raw, shared, inputs)
    group = state.tp[SHAPES[shape]["world"]][0]
    rows, outs = _route_row_runs(layer, inputs, ref)
    same = all(_identical(t, group) for t in inputs)
    return [
        dict(
            r,
            M=ROUTE_ROWS[shape][0],
            identical=_identical(outs[r["variant"]], group),
            inputs_identical=same,
        )
        for r in rows
    ]


@pytest.mark.parametrize("shape", list(ROUTE_ROWS))
def test_route_row_arithmetic(pool, shape):
    rows = _member_rows(pool.run("route_rows", shape=shape), shape)
    _assert_verified(rows)
    _assert_route_rows(rows, ROUTE_ROWS[shape][1], r"a8w4_down_prefill_bm\d+_tp")


# --- 2.19 the prefill Down_tp's store order and prologue (DownTP.LAS / PRO) -----------------------------------------
# Why: DOWN_TUNE's LAS (K < 512: block n-1's route stores after block n's compute stage) and PRO (the first weight
# blocks' loads ahead of the activations' gather) change neither a kernel name nor the bits; the basic tests and the
# benchmark check the tolerance only, and 2.16 turns off CW / PG alone. Here Qwen TP2 (LAS) and TP4 (PRO and LAS) at
# M 4096, the prefill Down_tp, run twice on the same inputs, with DOWN_TUNE and with LAS / PRO off: the same path,
# the same bits, against the FP32 reference, no error bits.
STORE_ORDER_TOKENS = 4096
STORE_ORDER_FIELDS = ("LAS", "PRO")


def _job_store_order(state, shape):
    from aiter.ops.flydsl import mega_moe_tp_gfx942 as mod

    if not state.member(shape):
        return None
    layer, raw, shared = state.get(shape)
    M, saved = STORE_ORDER_TOKENS, mod.DOWN_TUNE
    spec = saved[(SHAPES[shape]["world"], SHAPES[shape]["H"])]
    if not isinstance(spec, dict):
        spec = next(f for up_to, f in spec if up_to is None or M <= up_to)

    def strip(fields):
        return {k: v for k, v in fields.items() if k not in STORE_ORDER_FIELDS}

    off = {
        k: strip(v) if isinstance(v, dict) else tuple((u, strip(f)) for u, f in v)
        for k, v in saved.items()
    }
    inputs = state.inputs(shape, M, 3)
    layer._seen.clear()  # a first call's wait bound: either run may compile
    y = layer.forward(*inputs).clone()
    path = ">".join(layer.last_path)
    layer._seen.clear()
    mod.DOWN_TUNE = off
    try:
        y_off = layer.forward(*inputs)
    finally:
        mod.DOWN_TUNE = saved
    return [
        dict(
            M=M,
            path=path,
            path_off=">".join(layer.last_path),
            want=_want(layer, M),
            got=_got(path),
            fields=sorted(set(spec) & set(STORE_ORDER_FIELDS)),
            same=torch.equal(y, y_off),
            bits=layer.poll_errors(),
            **_verify(state, shape, raw, shared, inputs, y),
        )
    ]


@pytest.mark.parametrize("shape", ("tp2", "tp4"))
def test_store_order(pool, shape):
    rows = _member_rows(pool.run("store_order", shape=shape), shape)
    _assert_verified(rows)
    _assert_paths(rows, SHAPES[shape]["shared"])
    for r in rows:
        assert "LAS" in r["fields"] and r["path_off"] == r["path"], r
        assert re.search(r"a8w4_down_prefill_bm\d+_tp", r["path"]), r
        assert r["same"] and r["bits"] == 0, r


# =====================================================================================================================
# DP section: comm_mode="ag_rs" (DP4 attention + TP4 MoE), shape ds_dp4. Every rank passes its own M_r tokens (the
# same M_r on every rank); the layer gathers all world * M_r rows (rank r's at [r * M_r, (r + 1) * M_r)), runs this
# rank's slice of the layer on them and reduce-scatters the partial sums back to the tokens' ranks. Inputs: the whole
# batch generated on rank 0 and broadcast (``_Rank.inputs`` of world * M_r rows), every rank passes its rows. Each
# rank checks its output against its rows of the FP32 reference summed over the group (the acceptance of region 1);
# the outputs differ across ranks, so instead of their cross-rank identity a second call on the same inputs must give
# bitwise the same output. D.1 holds the basic tests (-m basic), the rest is other coverage. Pinned: a Gate/Up kernel
# ran, the shared expert ran, and the communication (dp_comm): before the first Gate/Up kernel one all-gather or a
# fused communication kernel (the rows gathered quantized), after it fused communication kernels (the word "tp" in
# their names, as in region 1) or one reduce-scatter that sums in rank order (never RCCL's ring reduce-scatter), no
# all-reduce; in D.1 and D.10 also the tier family and the fused kernels the rules give that M (_want, as in region 1,
# the fused entry by the layer's own rule). Not pinned here: which all-gather an M_r takes, and the ordered
# reduce-scatter (on no forward path of ds_dp4): D.2 tests both on the communicator.
# =====================================================================================================================
DP_SHAPE = "ds_dp4"
AG_CA, AG_RCCL = "custom_all_gather", "rccl_all_gather"
RS_CA, RS_RCCL = "custom_reduce_scatter", "rccl_reduce_scatter"
RS_A2A = "rccl_all_to_all"


def dp_comm(path):
    """The communication of an ag_rs path: (entry, exit), None when broken. entry: the one all-gather (AG_CA /
    AG_RCCL), before the first Gate/Up kernel, or FUSED_COMM for no all-gather and a fused communication kernel (the
    word "tp") up to the first Gate/Up kernel; exit: the one reduce-scatter that sums in rank order (RS_CA / RS_A2A),
    after the first Gate/Up kernel, or FUSED_COMM for none and a fused communication kernel after it. None too with
    an all-reduce, with RCCL's reduce-scatter (its ring adds in BF16 hop by hop) and without a Gate/Up kernel.
    """
    kernels = path.split(">")
    first = next(
        (i for i, k in enumerate(kernels) if k.startswith(GATEUP_PREFIX)), None
    )
    if first is None or any(k in (CA, RCCL, RS_RCCL) for k in kernels):
        return None
    fused = [TP_WORD in k.split("_") for k in kernels]
    ags = [i for i, k in enumerate(kernels) if k in (AG_CA, AG_RCCL)]
    rss = [i for i, k in enumerate(kernels) if k in (RS_CA, RS_A2A)]
    if ags:
        entry = kernels[ags[0]] if ags == ags[:1] and ags[0] < first else None
    else:
        entry = FUSED_COMM if any(fused[: first + 1]) else None
    if rss:
        exit_ = kernels[rss[0]] if rss == rss[:1] and rss[0] > first else None
    else:
        exit_ = FUSED_COMM if any(fused[first + 1 :]) else None
    return None if entry is None or exit_ is None else (entry, exit_)


def _dp_known_path(path):
    """A path of the ag_rs mode: a Gate/Up kernel, the shared expert's steps and its communication (dp_comm)."""
    return (
        gateup_tier(path) is not None and has_shared(path) and dp_comm(path) is not None
    )


def _dp_full(state, m, g):
    """Input group g of the DP case M_r = m: the whole batch, world * m rows (generated on rank 0 and broadcast)."""
    return state.inputs(DP_SHAPE, SHAPES[DP_SHAPE]["world"] * m, g)


def _dp_mine(state, full):
    """This rank's rows [rank * M_r, (rank + 1) * M_r) of a whole batch (contiguous views)."""
    m = full[0].shape[0] // SHAPES[DP_SHAPE]["world"]
    return tuple(t[state.rank * m : (state.rank + 1) * m] for t in full)


def _dp_reference(state, raw, shared, full):
    """This rank's rows of the FP32 reference of the whole batch (``reference_rank`` summed over the group;
    collective)."""
    m = full[0].shape[0] // SHAPES[DP_SHAPE]["world"]
    ref = _group_reference(state, DP_SHAPE, raw, shared, full)
    return ref[state.rank * m : (state.rank + 1) * m]


def _dp_verify(state, raw, shared, full, y):
    """Check this rank's output y against its rows of the reference; whether the whole batch is bitwise the same on
    every rank (collective)."""
    group = state.tp[SHAPES[DP_SHAPE]["world"]][0]
    res = check(y, _dp_reference(state, raw, shared, full))
    res["inputs_identical"] = all(_identical(t, group) for t in full)
    return res


def _rank_rows(results):
    return [dict(r, rank=rank) for rank, part in enumerate(results) for r in part]


def _assert_dp_verified(rows):
    bad = [
        r
        for r in rows
        if not (r["ok"] and r["inputs_identical"] and r.get("repeatable", True))
    ]
    assert not bad, "wrong or unrepeatable outputs:\n" + "\n".join(map(str, bad))


# --- D.1 basic tests (-m basic): one M_r per path, each called twice: 1 (decode: the sum in the Down decode kernel),
# 4 (streaming: sum_tp), 32 (streaming: tp_reduce) and 2048 (prefill on 8192 rows: the sum streamed out of the Down).
DP_BASIC = (1, 4, 32, 2048)


def _job_dp_check(state, tokens):
    layer, raw, shared = state.get(DP_SHAPE)
    world, rows = SHAPES[DP_SHAPE]["world"], []
    for m in tokens:
        full = _dp_full(state, m, 0)
        y = layer.forward(*_dp_mine(state, full)).clone()
        path = ">".join(layer.last_path)
        again = layer.forward(*_dp_mine(state, full))
        rows.append(
            dict(
                M=m,
                path=path,
                want=_want(layer, world * m, dp=True),
                got=_got(path),
                repeatable=torch.equal(y, again),
                **_dp_verify(state, raw, shared, full, y),
            )
        )
    return rows


def _assert_dp_paths(rows):
    """Every row's path (_job_dp_check): an ag_rs path with the shared expert, and what the rules give its M_r."""
    bad = [r for r in rows if not (_dp_known_path(r["path"]) and r["got"] == r["want"])]
    assert not bad, "paths off the rules:\n" + "\n".join(
        f"rank {r['rank']} M_r={r['M']}: want {r['want']}, got {r['got']}, path {r['path']}"
        for r in bad
    )


@pytest.mark.basic
@pytest.mark.parametrize("m", DP_BASIC, ids=[f"{DP_SHAPE}_m{m}" for m in DP_BASIC])
def test_dp_basic(pool, m):
    rows = _rank_rows(pool.run("dp_check", tokens=[m]))
    _assert_dp_verified(rows)
    _assert_dp_paths(rows)


# --- D.2 the all-gather / reduce-scatter rule ---------------------------------------------------------------------
# Why: neither the all-gather (every M_r of ds_dp4 takes the fused entry, a8w4_quant_ag_tp; the all-gather serves
# where _entry_fuses does not, e.g. with AITER_MEGA_MOE_TP_DP_ENTRY=0) nor the reduce-scatter that sums in rank order
# (reduce_scatter_ordered: every M_r fuses its sum) is on a forward path of ds_dp4, so neither the basic tests nor the
# benchmark run them. The layer's communicator gathers BF16 x [M_r, 5120] with
# int32 / float32 routing on both sides of AG_RCCL_MIN_BYTES (custom below, RCCL from there on) and reduce-scatters
# random BF16 partials [4 M_r, 5120] (exponents spread over 2^-16..2^16, so that the order of the sum shows): the
# custom reduce-scatter where its should_custom_rs takes them (M_r 614, 615), else an all-to-all and the sum on this
# rank (M_r 2048: past its size cap); with the custom communicator off (as where aiter disables it: RCCL, the routing
# packed into one gather; the all-to-all) at M_r 8. The gather exact; the reduce-scatter bitwise the f32 sum of the
# ranks' partials in rank order 0..3, rounded to BF16 once (the DP sum rule).
def _dp_rule_cases(world, hidden):
    """(M_r, all-gather) on both sides of the all-gather threshold of a TP size, BF16 rows of ``hidden``."""
    from aiter.ops.flydsl.mega_moe_tp_gfx942 import AG_RCCL_MIN_BYTES

    # the first M_r whose x reaches the threshold
    ag = -(-AG_RCCL_MIN_BYTES[world] // (2 * hidden))
    return [(ag - 1, AG_CA), (ag, AG_RCCL)]


# M_r whose partials the custom reduce-scatter does not take (should_custom_rs: AITER_CUSTOM_RS_MAX_SIZE, 64 MiB)
DP_RS_A2A_TOKENS = 2048


def _job_dp_comm_rule(state):
    s, dev, rank = SHAPES[DP_SHAPE], state.device, state.rank
    comm, world, H = state.get(DP_SHAPE)[0]._comm, s["world"], s["H"]
    group = state.tp[world][0]
    width = s["topk"] + 1

    def rows_of(r, m):
        gen = torch.Generator(device=dev).manual_seed(SEED + 7919 * r + m)
        x = torch.randint(-8, 9, (m, H), generator=gen, device=dev)
        ids = torch.randint(
            -1, s["E"] + 1, (m, width), generator=gen, device=dev, dtype=torch.int32
        )
        tw = torch.randn((m, width), generator=gen, device=dev)
        return x.to(torch.bfloat16), ids, tw

    def partials(m):
        """This rank's partials [world * m, H] and the rule's sum of its rows (f32, rank order, rounded once)."""
        gen = torch.Generator(device=dev).manual_seed(SEED + 7919 * rank + m + 1)
        exp = torch.randint(-16, 17, (world * m, H), generator=gen, device=dev)
        part = torch.randn((world * m, H), generator=gen, device=dev) * torch.exp2(
            exp.float()
        )
        part = part.to(torch.bfloat16)
        parts = [torch.empty_like(part) for _ in range(world)]
        dist.all_gather(parts, part, group=group)
        mine = slice(rank * m, (rank + 1) * m)
        acc = parts[0][mine].float()
        for p in parts[1:]:
            acc += p[mine].float()
        return part, acc.to(torch.bfloat16)

    cases = [(m, ag, True) for m, ag in _dp_rule_cases(world, H)] + [
        (DP_RS_A2A_TOKENS, AG_RCCL, True),
        (8, AG_RCCL, False),
    ]
    rows = []
    for m, ag, custom in cases:
        part, total = partials(m)
        saved = comm.ca
        if not custom:
            comm.ca = None
        try:
            rs = RS_A2A
            if comm.ca is not None and comm.ca.should_custom_rs(part, 0):
                rs = RS_CA
            got = comm.all_gather(*rows_of(rank, m))
            want = [torch.cat(t) for t in zip(*(rows_of(r, m) for r in range(world)))]
            out = torch.empty((m, H), dtype=torch.bfloat16, device=dev)
            comm.reduce_scatter_ordered(part, out)
            torch.cuda.synchronize(dev)
        finally:
            comm.ca = saved
        rows.append(
            {
                "M_r": m,
                "custom": custom,
                "want": (ag, rs),
                "got": (comm.last_ag, comm.last_rs),
                "gather_exact": all(torch.equal(a, b) for a, b in zip(got, want)),
                "rs_exact": torch.equal(out, total),
            }
        )
    return rows


def test_dp_all_gather_reduce_scatter_rule(pool):
    for rank, rows in enumerate(pool.run("dp_comm_rule")):
        # both reduce-scatters of reduce_scatter_ordered ran
        assert {r["got"][1] for r in rows} == {RS_CA, RS_A2A}, rows
        for r in rows:
            assert (
                r["got"] == r["want"] and r["gather_exact"] and r["rs_exact"]
            ), f"rank {rank}: {r}"


# --- D.3 padding rows -------------------------------------------------------------------------------------------
# Why: the benchmark and the basic tests send real tokens only. Serving pads every rank to the same M_r with rows
# routed to -1 in every column (output 0, no shared expert) and may mask a token's first route (its shared expert
# dropped as well, its other routes kept). Rank r pads its last 0, 1, M_r / 2, M_r rows (the last rank only padding,
# random x in every padding row) and masks the first route of its first real row; M_r 2 (8 rows, past the decode
# tier: sum_tp; padding on the decode tier: D.14), 300 (streaming: tp_reduce), 1024 (prefill: the sum streamed out of
# the Down).
DP_PAD_TOKENS = (2, 300, 1024)


def _dp_pad(full, m):
    """Pad a whole batch in place as above; returns the padding rows' mask."""
    x, _, ids = full
    pad = torch.zeros(x.shape[0], dtype=torch.bool, device=x.device)
    for r, n in enumerate((0, 1, m // 2, m)):
        pad[r * m + m - n : (r + 1) * m] = True
        if n < m:
            ids[r * m, 0] = -1
    ids[pad] = -1
    return pad


def _job_dp_padding(state):
    layer, raw, shared = state.get(DP_SHAPE)
    rows = []
    for m in DP_PAD_TOKENS:
        full = _dp_full(state, m, 1)
        pad = _dp_mine(state, (_dp_pad(full, m),))[0]
        y = layer.forward(*_dp_mine(state, full))
        rows.append(
            dict(
                M=m,
                path=">".join(layer.last_path),
                pads=int(pad.sum()),
                pad_zero=bool((y[pad] == 0).all()),
                **_dp_verify(state, raw, shared, full, y),
            )
        )
    return rows


def test_dp_padding_rows(pool):
    rows = _rank_rows(pool.run("dp_padding"))
    _assert_dp_verified(rows)
    for r in rows:
        pads = (0, 1, r["M"] // 2, r["M"])[r["rank"]]
        assert r["pads"] == pads and r["pad_zero"] and _dp_known_path(r["path"]), r


# --- D.4 AR and DP layers interleaved ---------------------------------------------------------------------------
# Why: the benchmark and the other tests run one layer at a time; a server may keep layers of both modes in one
# process (e.g. an MTP layer in AR next to DP main layers). Here a ds_layer_tp4 (ar) and a ds_dp4 (ag_rs) instance
# alternate on the same group, sharing one communicator: the fused sums of both modes (decode, sum_tp, the prefill
# Down's) and the ag_rs mode's fused entry (a8w4_quant_ag_tp) in between.
DP_ALTERNATE = (
    ("ds_layer_tp4", 16),
    (DP_SHAPE, 4),
    ("ds_layer_tp4", 2048),
    (DP_SHAPE, 1024),
    (DP_SHAPE, 1),
    ("ds_layer_tp4", 1),
)


def _job_dp_alternate(state):
    rows = []
    for shape, m in DP_ALTERNATE:
        layer, raw, shared = state.get(shape)
        if shape == DP_SHAPE:
            full = _dp_full(state, m, 3)
            y = layer.forward(*_dp_mine(state, full))
            res = _dp_verify(state, raw, shared, full, y)
        else:
            inputs = state.inputs(shape, m, 3)
            y = layer.forward(*inputs)
            res = _verify(state, shape, raw, shared, inputs, y)
        rows.append(dict(shape=shape, M=m, path=">".join(layer.last_path), **res))
    return rows


def test_dp_ar_interleaved(pool):
    for rank, rows in enumerate(pool.run("dp_alternate")):
        assert [(r["shape"], r["M"]) for r in rows] == list(DP_ALTERNATE)
        dp = [r for r in rows if r["shape"] == DP_SHAPE]
        ar = [r for r in rows if r["shape"] != DP_SHAPE]
        _assert_dp_verified(dp)
        _assert_verified(ar)
        assert all(_dp_known_path(r["path"]) for r in dp), (rank, dp)
        assert all(_known_path(r["path"]) for r in ar), (rank, ar)


# --- D.5 CUDA graph capture and replay ----------------------------------------------------------------------------
# Why: the benchmark and the basic tests run eagerly; serving captures the decode batches in CUDA graphs. After
# prepare([M_r]) forward is captured once (static buffers) and replayed on two other input groups, once per exit:
# M_r 1 (decode: the sum in the Down decode kernel), 16 (sum_tp), 64 (tp_reduce) and 1024 (the prefill Down's sum),
# each after the fused entry (a8w4_quant_ag_tp, its epochs advanced by the kernel): the path the rules give (_want).
DP_GRAPH_TOKENS = (1, 16, 64, 1024)


def _job_dp_graph(state, m):
    layer, raw, shared = state.get(DP_SHAPE)
    dev = state.device
    layer.prepare([m])
    xs, tws, idss = (t.clone() for t in _dp_mine(state, _dp_full(state, m, 0)))
    ys = torch.empty_like(xs)
    side = torch.cuda.Stream(device=dev)
    side.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(side):
        layer.forward(xs, tws, idss, out=ys)
    torch.cuda.current_stream(dev).wait_stream(side)
    torch.cuda.synchronize(dev)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        layer.forward(xs, tws, idss, out=ys)
    path = ">".join(layer.last_path)
    want = _want(layer, SHAPES[DP_SHAPE]["world"] * m, dp=True)
    rows = []
    for g in (1, 2):
        full = _dp_full(state, m, g)
        for static, t in zip((xs, tws, idss), _dp_mine(state, full)):
            static.copy_(t)
        graph.replay()
        torch.cuda.synchronize(dev)
        rows.append(
            dict(
                M=m,
                g=g,
                path=path,
                want=want,
                got=_got(path),
                **_dp_verify(state, raw, shared, full, ys),
            )
        )
    graph.reset()
    return rows


@pytest.mark.parametrize("m", DP_GRAPH_TOKENS, ids=[f"m{m}" for m in DP_GRAPH_TOKENS])
def test_dp_cuda_graph(pool, m):
    rows = _rank_rows(pool.run("dp_graph", m=m))
    _assert_dp_verified(rows)
    _assert_dp_paths(rows)


# --- D.6 out=, M_r = 0 ------------------------------------------------------------------------------------------
# Why: the benchmark and the basic tests never pass ``out`` and never send M_r = 0. ``out`` (NaN-filled) must hold
# the output and be returned at every exit: M_r 1 (decode: this rank's rows copied into it), 8 (sum_tp), 300
# (tp_reduce) and 1024 (the prefill Down's sum), which store the sums straight into it; M_r = 0 on every rank returns
# an empty output, launches nothing and communicates nothing.
DP_OUT_TOKENS = (1, 8, 300, 1024)


def _job_dp_out_arg(state):
    layer, raw, shared = state.get(DP_SHAPE)
    s, dev = SHAPES[DP_SHAPE], state.device
    rows = []
    for m in DP_OUT_TOKENS:
        full = _dp_full(state, m, 1)
        out = torch.full((m, s["H"]), float("nan"), dtype=torch.bfloat16, device=dev)
        y = layer.forward(*_dp_mine(state, full), out=out)
        rows.append(
            dict(
                M=m,
                path=">".join(layer.last_path),
                returned_out=y is out,
                **_dp_verify(state, raw, shared, full, out),
            )
        )
    width = s["topk"] + 1
    y = layer.forward(
        torch.empty((0, s["H"]), dtype=torch.bfloat16, device=dev),
        torch.empty((0, width), dtype=torch.float32, device=dev),
        torch.empty((0, width), dtype=torch.int32, device=dev),
    )
    return {"rows": rows, "empty": (tuple(y.shape), tuple(layer.last_path))}


def test_dp_out_argument_and_empty_batch(pool):
    for rank, res in enumerate(pool.run("dp_out_arg")):
        _assert_dp_verified(res["rows"])
        assert [r["M"] for r in res["rows"]] == list(DP_OUT_TOKENS)
        for r in res["rows"]:
            assert r["returned_out"] and _dp_known_path(r["path"]), (rank, r)
        assert res["empty"] == ((0, SHAPES[DP_SHAPE]["H"]), ()), (rank, res["empty"])


# --- D.7 rejected arguments, ranks disagreeing on M_r -----------------------------------------------------------
# Why: the benchmark and the basic tests pass valid arguments only. Rank 0 alone calls forward with each wrong
# argument: every check must raise before the first collective (a rank waiting in one would hang the job). Then with
# moe_a8w4.DEBUG_CHECKS every rank calls forward and the last one passes one token more: every rank raises (the
# counts are compared over the gloo group); afterwards the layer still runs.
def _job_dp_errors(state):
    layer = state.get(DP_SHAPE)[0]
    if state.rank != 0:
        return None
    s, dev = SHAPES[DP_SHAPE], state.device
    m, H = 8, s["H"]
    x, tw, ids = state.inputs(DP_SHAPE, m, 0, share=False)
    big_m = MAX_TOKENS // s["world"] + 1
    big = (
        torch.zeros((big_m, H), dtype=torch.bfloat16, device=dev),
        tw[:1].expand(big_m, -1).contiguous(),
        ids[:1].expand(big_m, -1).contiguous(),
    )
    cases = [
        ("x dtype", lambda: layer.forward(x.float(), tw, ids), ValueError, "x must be"),
        (
            "x hidden",
            lambda: layer.forward(x[:, :-512].contiguous(), tw, ids),
            ValueError,
            "x must be",
        ),
        (
            "x not contiguous",
            lambda: layer.forward(x.t().contiguous().t(), tw, ids),
            ValueError,
            "x must be",
        ),
        (
            "routing without the shared column",
            lambda: layer.forward(x, tw[:, :-1], ids[:, :-1]),
            ValueError,
            "topk",
        ),
        (
            "routing rows",
            lambda: layer.forward(x, tw[:-1], ids[:-1]),
            ValueError,
            "topk",
        ),
        (
            "ids float",
            lambda: layer.forward(x, tw, ids.float()),
            TypeError,
            "topk_ids",
        ),
        (
            "weights int",
            lambda: layer.forward(x, tw.to(torch.int32), ids),
            TypeError,
            "topk_weights",
        ),
        (
            "x on the CPU",
            lambda: layer.forward(x.cpu(), tw, ids),
            ValueError,
            "is on cpu",
        ),
        (
            "ids on the CPU",
            lambda: layer.forward(x, tw, ids.cpu()),
            ValueError,
            "is on cpu",
        ),
        (
            "M_r > max_local_tokens",
            lambda: layer.forward(*big),
            ValueError,
            "max_local_tokens",
        ),
        (
            "out of the whole batch",
            lambda: layer.forward(
                x,
                tw,
                ids,
                out=torch.empty((s["world"] * m, H), dtype=torch.bfloat16, device=dev),
            ),
            ValueError,
            "out",
        ),
        (
            "out dtype",
            lambda: layer.forward(x, tw, ids, out=x.float()),
            ValueError,
            "out",
        ),
        (
            "out not contiguous",
            lambda: layer.forward(
                x,
                tw,
                ids,
                out=torch.empty((H, m), dtype=torch.bfloat16, device=dev).t(),
            ),
            ValueError,
            "out",
        ),
        (
            "out on the CPU",
            lambda: layer.forward(
                x, tw, ids, out=torch.empty((m, H), dtype=torch.bfloat16)
            ),
            ValueError,
            "out",
        ),
        (
            "forward tail",
            lambda: layer.forward(x, tw, ids, tail=object()),
            ValueError,
            "tail",
        ),
    ]
    failures = []
    for name, fn, exc, text in cases:
        try:
            fn()
        except exc as e:
            if text not in str(e):
                failures.append(f"{name}: message {str(e)!r} does not mention {text!r}")
        except Exception as e:  # noqa: BLE001
            failures.append(f"{name}: raised {type(e).__name__}: {e}")
        else:
            failures.append(f"{name}: no error")
    return failures


def _job_dp_mismatch(state):
    from aiter.ops.flydsl import moe_a8w4

    layer = state.get(DP_SHAPE)[0]
    m = 4 + int(state.rank == SHAPES[DP_SHAPE]["world"] - 1)
    x, tw, ids = state.inputs(DP_SHAPE, m, 0, share=False)
    saved, moe_a8w4.DEBUG_CHECKS = moe_a8w4.DEBUG_CHECKS, True
    try:
        layer.forward(x, tw, ids)
    except ValueError as e:
        return str(e)
    finally:
        moe_a8w4.DEBUG_CHECKS = saved
    return None


def test_dp_rejected_arguments(pool):
    failures = pool.run("dp_errors")[0]
    assert not failures, "\n".join(failures)
    for rank, msg in enumerate(pool.run("dp_mismatch")):
        assert msg is not None and "same M_r" in msg, (rank, msg)
    rows = _rank_rows(pool.run("dp_check", tokens=[4]))
    _assert_dp_verified(rows)


# --- D.8 the DP path checks themselves (CPU only) -----------------------------------------------------------------
# Why: as 2.10: the tests above only see the paths this code takes, so checks that accepted anything would pass them
# all. dp_comm's verdicts on fused communication kernels (the ag_rs mode's "_rs" names), on RCCL's reduce-scatter
# (rejected: its ring adds in BF16 hop by hop, not the f32 sum in rank order) and on broken paths (no / several /
# misplaced all-gathers or reduce-scatters, an all-reduce, no Gate/Up) are pinned here.
def test_dp_path_checks():
    mixed = f"{MIX}>a8w4_down_decode_mixed>shared_mixed"
    side = (
        f"a8w4_row_quant_decode>{PQ}>shared_fork>shared_split>a8w4_row_quant_decode>shared_join>"
        "a8w4_down_decode_pq_shared"
    )
    prefill = (
        "a8w4_stream_prep>shared_fold_gemm_gateup>shared_fold_mid>shared_fold_gemm_down>"
        f"{PF}>a8w4_row_quant_fp8>a8w4_down_prefill_bm64>sorted_sum"
    )
    cases = [  # path, dp_comm, _dp_known_path
        (f"{AG_CA}>{mixed}>{RS_CA}", (AG_CA, RS_CA), True),
        (f"{AG_RCCL}>{prefill}>{RS_A2A}", (AG_RCCL, RS_A2A), True),
        (f"{AG_RCCL}>{prefill}>{RS_RCCL}", None, False),  # RCCL's ring reduce-scatter
        (f"{AG_RCCL}>{side}>{RS_CA}", (AG_RCCL, RS_CA), True),
        (f"a8w4_row_quant_fp8>{AG_CA}>{side}>{RS_CA}", (AG_CA, RS_CA), True),
        (f"{AG_CA}>{prefill}_tp", (AG_CA, FUSED_COMM), True),  # sorted_sum_tp
        (f"a8w4_quant_ag_tp>{side}_tp", (FUSED_COMM, FUSED_COMM), True),
        (f"{AG_CA}>{side}_tp_rs", (AG_CA, FUSED_COMM), True),  # decode_tp, DEST "dp"
        (f"{AG_CA}>{ST16}>a8w4_down_stream_bm16>{RS_CA}", (AG_CA, RS_CA), False),
        (f"{AG_CA}>{mixed}", None, False),  # no reduce-scatter
        (f"{mixed}>{RS_CA}", None, False),  # no all-gather
        (f"{AG_CA}>{mixed}>{CA}", None, False),  # an all-reduce
        (f"{AG_CA}>{mixed}>{RS_CA}>{RCCL}", None, False),
        (f"{AG_CA}>{AG_RCCL}>{mixed}>{RS_CA}", None, False),
        (f"{AG_CA}>{mixed}>{RS_CA}>{RS_A2A}", None, False),
        (f"{mixed}>{AG_CA}>{RS_CA}", None, False),  # all-gather after Gate/Up
        (f"{AG_CA}>{RS_CA}>{mixed}", None, False),  # reduce-scatter before it
        (f"{AG_CA}>a8w4_down_decode>{RS_CA}", None, False),  # no Gate/Up
        (f"a8w4_quant_stp>{mixed}>{RS_CA}", None, False),  # no word "tp"
        (f"{mixed}>{CA}", None, False),  # the ar mode's path
    ]
    wrong = [
        (p, dp_comm(p), _dp_known_path(p))
        for p, *want in cases
        if [dp_comm(p), _dp_known_path(p)] != want
    ]
    assert not wrong, wrong
    assert comm_kind(f"{AG_CA}>{mixed}>{RS_CA}") is None
    assert _got(f"{AG_CA}>{side}_tp_rs") == (
        "decode",
        ("a8w4_down_decode_pq_shared_tp_rs",),
    )


# --- D.9 routing dtypes and strides -------------------------------------------------------------------------------
# Why: the benchmark and the tests above pass contiguous int32 ids and float32 weights only. Callers may pass int64
# ids, BF16 weights or column views of a wider buffer; the ag_rs mode converts the routing to contiguous int32 /
# float32 before its all-gather (the ar mode hands it to the single-GPU op unchanged, which
# op_tests/test_flydsl_moe_a8w4.py covers). Each variant must give bitwise the output of the contiguous int32 /
# float32 routing of the same values (M_r 8).
DP_DTYPE_TOKENS = 8


def _job_dp_routing_dtypes(state):
    layer = state.get(DP_SHAPE)[0]
    x, tw, ids = _dp_mine(state, _dp_full(state, DP_DTYPE_TOKENS, 2))
    tw16, width = tw.to(torch.bfloat16), ids.shape[1]
    want = layer.forward(x, tw16.float(), ids)
    wide_tw = torch.cat([tw16.float(), tw16.float()], dim=1)
    wide_ids = torch.cat([ids, ids], dim=1)
    variants = {
        "int64 ids, bf16 weights": (tw16, ids.long()),
        "column views": (wide_tw[:, :width], wide_ids[:, :width]),
    }
    return {
        name: torch.equal(layer.forward(x, w, i), want)
        for name, (w, i) in variants.items()
    }


def test_dp_routing_dtypes(pool):
    for rank, res in enumerate(pool.run("dp_routing_dtypes")):
        assert len(res) == 2 and all(res.values()), (rank, res)


# --- D.10 dispatch boundaries of the ag_rs mode -------------------------------------------------------------------
# Why: the benchmark and the basic tests take M_r in powers of two (and 12), and no boundary of the rules lies
# between two of them on both sides. Here every M_r where the rules (_want of world * M_r rows) change below
# DP_BOUNDARY_MAX_M runs on both sides (M_r - 1 and M_r), each called twice, against the FP32 reference and the
# rules: the fused decode's limits, sum_tp's rows (the workspace's mid_m), tp_reduce from FUSED_MIN_M /
# FUSED_MIN_BYTES, the sum streamed out of the prefill Down (STREAM_SPEC with the home-rank owners) and, where the
# layer has that rule, the fused entry (_entry_fuses). The boundaries come from the modules' constants (_boundaries),
# so changing a limit moves the cases with it.
DP_BOUNDARY_MAX_M = 512


def _job_dp_boundaries(state):
    layer = state.get(DP_SHAPE)[0]
    bounds = _boundaries(layer, DP_BOUNDARY_MAX_M, dp=True)
    return _job_dp_check(state, sorted({m for b in bounds for m in (b - 1, b)}))


def test_dp_dispatch_boundaries(pool):
    rows = _rank_rows(pool.run("dp_boundaries"))
    assert len({r["M"] for r in rows}) >= 4, rows
    _assert_dp_verified(rows)
    _assert_dp_paths(rows)


# --- D.11 the sum rule, bitwise -----------------------------------------------------------------------------------
# Why: the basic tests, the benchmark and the tests above check the outputs against the FP32 reference within its
# tolerance, which sums in another order pass too. The rule of the ag_rs mode: every token's output is its home
# rank's sum of the ranks' partials in float32, in rank order 0..world-1, rounded to BF16 once, for every M_r (never
# RCCL's ring reduce-scatter, which adds in BF16 hop by hop). One M_r per fused exit -- 1 (decode), 4 and 25 (sum_tp,
# 25 its largest), 300 (tp_reduce) and 700 (the prefill Down_tp) --: the output must equal bitwise that sum of the
# partials the exit adds. sum_tp and tp_reduce add every rank's single-GPU op output on the whole batch with the
# layer's route rows (its BF16 partial: moe_a8w4._flydsl_moe_a8w4_ptpc_tp with _TPHooks.stream_routes alone, whose
# last reduction is the op's a8w4_route_sum; the op's own streaming Down adds atomically). The prefill Down_tp's
# reduce workgroups sum the route rows into the partials themselves, and its DownTP may round or scale those rows
# otherwise than the single-GPU op's Down: there the partials are those in this rank's down_tp inbox, read right
# after the call (OWN_HOME: BF16 [world, rps, H], rps = ceil(M_r / TT) * TT with the TT of the DownTP the Down was
# compiled with; sender s's partials of this rank's tokens in region (s - rank - 1) % world, its own in region
# world - 1). The decode tier sums its float32 partials inside the Down decode kernel, so there the output must
# equal bitwise this rank's rows of an ar layer on the same weights and batch (whose decode sum follows the same
# order). No error bits, no RCCL reduce-scatter.
DP_RULE_TOKENS = (1, 4, 25, 300, 700)


def _job_dp_sum_rule(state):
    from aiter.ops.flydsl import moe_a8w4
    from aiter.ops.flydsl.kernels.mega_moe_tp_gfx942 import down_tp
    from aiter.ops.flydsl.mega_moe_tp_gfx942 import MegaMoeTPGfx942

    layer, raw, shared = state.get(DP_SHAPE)
    world, dev = SHAPES[DP_SHAPE]["world"], state.device
    group, cpu = state.tp[world]
    ar = MegaMoeTPGfx942(
        make_config("ds_layer_tp4", state.rank),
        **to_megamoe_layout(raw),
        **shared_kwargs(shared),
        group=group,
        device=dev,
        cpu_group=cpu,
    )
    compile_down_tp, specs = down_tp.compile_down_tp, []

    def probe(**kw):  # the DownTP the prefill Down_tp is compiled with
        specs.append(kw["tp"])
        return compile_down_tp(**kw)

    def rank_order_sum(parts):
        acc = parts[0].float()
        for p in parts[1:]:
            acc += p.float()
        return acc.to(torch.bfloat16)

    rows = []
    try:
        for m in DP_RULE_TOKENS:
            full = _dp_full(state, m, 1)
            x, tw, ids = full
            specs.clear()
            down_tp.compile_down_tp = probe
            try:
                y = layer.forward(*_dp_mine(state, full)).clone()
            finally:
                down_tp.compile_down_tp = compile_down_tp
            path = ">".join(layer.last_path)
            mine = slice(state.rank * m, (state.rank + 1) * m)
            tier = _want(layer, world * m, dp=True)[0]
            if any(
                re.fullmatch(r"a8w4_down_prefill_bm\d+_tp_rs", k)
                for k in layer.last_path
            ):
                # before any other call: the next one's partials land in the inbox
                assert len(specs) == 1, (path, specs)
                H, tt = x.shape[1], specs[0].TT
                rps = -(-m // tt) * tt
                box = layer._ws.inbox.view(-1)[: world * rps * H].view(world, rps, H)
                regions = [(s - state.rank - 1) % world for s in range(world)]
                ref, want = "inbox", rank_order_sum([box[i, :m] for i in regions])
            elif tier == "decode":
                ref, want = "ar", ar.forward(*full)[mine]
            else:
                part = torch.empty_like(x)
                moe_a8w4._flydsl_moe_a8w4_ptpc_tp(
                    x,
                    layer._weights,
                    tw.float().contiguous(),
                    ids.int().contiguous(),
                    output=part,
                    swiglu_limit=layer._limit,
                    hooks=moe_a8w4._TPHooks(stream_routes=True),
                )
                parts = [torch.empty_like(part) for _ in range(world)]
                dist.all_gather(parts, part, group=group)
                ref, want = "op", rank_order_sum([p[mine] for p in parts])
            rows.append(
                dict(
                    M=m,
                    tier=tier,
                    ref=ref,
                    path=path,
                    rule=torch.equal(y, want),
                    bits=layer.poll_errors() | ar.poll_errors(),
                    **_dp_verify(state, raw, shared, full, y),
                )
            )
    finally:
        ar.close()
    return rows


def test_dp_sum_rule(pool):
    rows = _rank_rows(pool.run("dp_sum_rule"))
    _assert_dp_verified(rows)
    assert {r["tier"] for r in rows} == {"decode", "stream", "prefill"}, rows
    bad = [
        r
        for r in rows
        if not (r["rule"] and r["bits"] == 0 and RS_RCCL not in r["path"].split(">"))
    ]
    assert not bad, "off the sum rule:\n" + "\n".join(map(str, bad))


# --- D.12 the fused entry's waits: a late rank, a rank that skips a call, reset() ----------------------------------
# Why: the benchmark and the tests above start every rank's entry (a8w4_quant_ag_tp) together and never time out;
# 2.13 tests the ar mode's waits. Per M_r 1 (the decode exit) and 256 (tp_reduce's): a rank 0.5 s late gives right
# sums and no error bits; with the wait bound cut to 50 ms and the last rank skipping a call, the others give up
# within the bound with the entry's error bit (quant_ag_tp.ERR_TIMEOUT; besides it only their exit's, _timeout_bit),
# check_errors() raises once and clears it, and the skipping rank's call after that returns within the bound (its
# output unchecked: the others summed partials of its previous rows); reset() restores right sums, no error bits.
DP_WAIT_TOKENS = (1, 256)


def _job_dp_peer_wait(state, m):
    from aiter.ops.flydsl import mega_moe_tp_gfx942 as mod
    from aiter.ops.flydsl import moe_a8w4
    from aiter.ops.flydsl.kernels.mega_moe_tp_gfx942 import quant_ag_tp

    layer, raw, shared = state.get(DP_SHAPE)
    world, dev = SHAPES[DP_SHAPE]["world"], state.device
    cpu = state.tp[world][1]
    laggard = state.rank == world - 1
    want = _want(layer, world * m, dp=True)

    def verified(step, full, late=False):
        torch.cuda.synchronize(dev)
        dist.barrier(group=cpu)
        if late:
            time.sleep(0.5)
        y = layer.forward(*_dp_mine(state, full))
        path = ">".join(layer.last_path)
        res = _dp_verify(state, raw, shared, full, y)
        return dict(step=step, M=m, path=path, want=want, got=_got(path), **res)

    rows = [verified("warm", _dp_full(state, m, 0))]
    rows.append(verified("late", _dp_full(state, m, 1), late=laggard))
    res = {"late_bits": layer.poll_errors(), "entry_bit": quant_ag_tp.ERR_TIMEOUT}
    res["exit_bit"] = _timeout_bit(want[1])
    # the last rank skips the call (wait bound 50 ms), then calls after the others gave up
    mine = _dp_mine(state, _dp_full(state, m, 2))
    torch.cuda.synchronize(dev)
    dist.barrier(group=cpu)
    saved = mod.WAIT_S, mod.FIRST_WAIT_S, moe_a8w4.DEBUG_CHECKS
    # DEBUG_CHECKS off: its M_r check is a collective the skipping rank would not join
    mod.WAIT_S = mod.FIRST_WAIT_S = 0.05
    moe_a8w4.DEBUG_CHECKS = False
    try:
        began = time.perf_counter()
        if not laggard:
            layer.forward(*mine)
        torch.cuda.synchronize(dev)
        res["took"] = time.perf_counter() - began
        res["bits"] = layer.poll_errors()
        try:
            layer.check_errors()
            res["raised"] = None
        except RuntimeError as e:
            res["raised"] = str(e)
        res["cleared"] = layer.poll_errors()
        dist.barrier(group=cpu)
        if laggard:
            began = time.perf_counter()
            layer.forward(*mine)
            torch.cuda.synchronize(dev)
            res["took"] = time.perf_counter() - began
    finally:
        mod.WAIT_S, mod.FIRST_WAIT_S, moe_a8w4.DEBUG_CHECKS = saved
    layer.reset()
    rows += [verified("reset", _dp_full(state, m, g)) for g in (0, 3)]
    res["reset_bits"] = layer.poll_errors()
    return dict(res, rows=rows)


@pytest.mark.parametrize("m", DP_WAIT_TOKENS, ids=[f"m{m}" for m in DP_WAIT_TOKENS])
def test_dp_entry_waits(pool, m):
    world = SHAPES[DP_SHAPE]["world"]
    for rank, res in enumerate(pool.run("dp_peer_wait", m=m)):
        rows = [dict(r, rank=rank) for r in res["rows"]]
        _assert_dp_verified(rows)
        _assert_dp_paths(rows)
        assert rows[0]["got"][1][0] == "a8w4_quant_ag_tp", rows[0]
        assert res["late_bits"] == 0, f"rank {rank}: error bits after a late peer {res}"
        assert res["took"] < 5.0 and res["cleared"] == res["reset_bits"] == 0, res
        if rank == world - 1:  # skipped
            assert res["bits"] == 0 and res["raised"] is None, res
        else:
            either = res["entry_bit"] | res["exit_bit"]
            assert res["bits"] & res["entry_bit"] and not res["bits"] & ~either, res
            assert res["raised"] and "gave up" in res["raised"], res


# --- D.13 the fused entry's rows, bitwise ---------------------------------------------------------------------------
# Why: the benchmark's and the tests' rows are Gaussian, and the tests above check outputs within the FP32 reference's
# tolerance (D.11 bitwise, on such rows only): none has a row whose scale takes quant_ag_tp's IEEE division (below
# SCALE_MIN, huge or NaN) or one dense in FP8 rounding ties, where a one-ulp slip of its corrected quotient shows.
# Here the rows a8w4_quant_ag_tp gathers on every rank (each rank's rows quantized by itself, with their routing) must
# be bitwise the op's input quantization of the whole batch (moe_a8w4._quantize, the single-GPU entry) and its
# routing, with no error bits: rows of 0, -0, huge, tiny, inf and NaN peaks, rows peaking on both sides of
# 240 * SCALE_MIN and at mantissas 1.875 and 1.5 (some 300 quotients a row on FP8 rounding ties, some 50 within one
# f32 ulp of one), the rest at scales spread over e^(3 N(0, 1)); M_r 1, 5 and 1100 (more than one row quad per
# workgroup).
DP_ENTRY_TOKENS = (1, 5, 1100)


def _job_dp_entry_bitwise(state):
    from aiter.ops.flydsl import moe_a8w4

    layer = state.get(DP_SHAPE)[0]
    world, dev = SHAPES[DP_SHAPE]["world"], state.device
    cpu = state.tp[world][1]
    rows = []
    for m in DP_ENTRY_TOKENS:
        M = world * m
        x, tw, ids = _dp_full(state, m, 0)
        # the same on every rank: rank 0's batch and a CPU generator
        gen = torch.Generator().manual_seed(SEED + m)
        x = (x.float() * torch.exp(torch.randn(M, 1, generator=gen) * 3).to(dev)).to(
            torch.bfloat16
        )
        peaks = (0.0, -0.0, 3.0e38, 1.0e-38, float("inf"), float("nan"))
        # Gaussian rows scaled to a peak: both sides of 240 * SCALE_MIN; mantissas 1.875 (exact FP8 ties) and 1.5
        scaled = (2.0e-16, 2.1e-16, 15.0, 3.0)
        base = x.float()
        for i, v in enumerate(peaks + scaled):
            r = (i * 7) % M
            if i >= len(peaks):
                x[r] = (base[r] / base[r].abs().max() * v).to(torch.bfloat16)
                continue
            x[r] = v
            if v > 1:
                x[r, ::3] = -v
        ids32, tw32 = ids.to(torch.int32).contiguous(), tw.float().contiguous()
        mine = slice(state.rank * m, (state.rank + 1) * m)
        # no exit between these calls: a rank refills its peers' inboxes once every peer's call ended (rule 3)
        torch.cuda.synchronize(dev)
        dist.barrier(group=cpu)
        xq, xs, ido, two = layer._quant_gather(M, x[mine], ids32[mine], tw32[mine])
        ref_q, ref_s = moe_a8w4._quantize(x, M, layer.cfg.model_dim, "bf16")
        rows.append(
            {
                "M": m,
                "q": torch.equal(xq.view(torch.uint8), ref_q.view(torch.uint8)),
                "s": torch.equal(xs.view(torch.int32), ref_s.view(torch.int32)),
                "ids": torch.equal(ido, ids32),
                "tw": torch.equal(two.view(torch.int32), tw32.view(torch.int32)),
                "bits": layer.poll_errors(),
            }
        )
    torch.cuda.synchronize(dev)
    dist.barrier(group=cpu)
    return rows


def test_dp_entry_bitwise(pool):
    rows = _rank_rows(pool.run("dp_entry_bitwise"))
    assert len(rows) == POOL_WORLD * len(DP_ENTRY_TOKENS), rows
    bad = [
        r
        for r in rows
        if not (r["q"] and r["s"] and r["ids"] and r["tw"] and r["bits"] == 0)
    ]
    assert not bad, "entry rows off the op's quantization:\n" + "\n".join(map(str, bad))


# --- D.14 the shared expert's decode modes ------------------------------------------------------------------------
# Why: as 2.15 for the ag_rs mode, of world * M_r rows (with DeepSeek-V4.1 TP4's decode tier limit at 6: M_r 1, pair;
# D.10's boundaries and D.3's padding check neither the mode's steps nor padding there). Each M_r of
# _shared_mode_tokens runs twice
# (the same bits) on Gaussian routing and on routing with rank 1's last row padding, rank 0's first route, rank 2's
# shared column and rank 3's middle routes masked, against the FP32 reference and the rules, with the mode's steps;
# the modes run must be the ones the rules give the tier.
def _dp_pad_routing(ids, m):
    """A copy of a whole batch's ids masked as above, and the padding rows' mask."""
    ids = ids.clone()
    pad = torch.zeros(ids.shape[0], dtype=torch.bool, device=ids.device)
    pad[2 * m - 1] = True
    ids[0, 0] = -1
    ids[2 * m, -1] = -1
    ids[3 * m, 2:4] = -1
    ids[pad] = -1
    return ids, pad


def _job_dp_shared_modes(state):
    layer, raw, shared = state.get(DP_SHAPE)
    world, rows = SHAPES[DP_SHAPE]["world"], []
    tokens, tier_modes = _shared_mode_tokens(layer, dp=True)
    for m, mode in tokens.items():
        x, tw, ids = _dp_full(state, m, 2)
        for padded in (False, True):
            ids_m, pad = _dp_pad_routing(ids, m) if padded else (ids, None)
            full = (x, tw, ids_m)
            y = layer.forward(*_dp_mine(state, full)).clone()
            path = ">".join(layer.last_path)
            again = layer.forward(*_dp_mine(state, full))
            mine = _dp_mine(state, (pad,))[0] if padded else None
            rows.append(
                dict(
                    M=m,
                    padded=padded,
                    mode=mode,
                    tier_modes=tier_modes,
                    path=path,
                    want=_want(layer, world * m, dp=True),
                    got=_got(path),
                    repeatable=torch.equal(y, again),
                    pad_zero=not padded or bool((y[mine] == 0).all()),
                    **_dp_verify(state, raw, shared, full, y),
                )
            )
    return rows


def test_dp_shared_decode_modes(pool):
    rows = _rank_rows(pool.run("dp_shared_modes"))
    _assert_tier_modes(rows)
    _assert_dp_verified(rows)
    _assert_dp_paths(rows)
    _assert_mode_steps(rows)


# --- D.15 the layer's kernel options -------------------------------------------------------------------------------
# Why: as 2.16 for the ag_rs mode, whose prefill Down_tp takes its column widths and prologue from DOWN_TUNE_DP by
# batch (PG up to M_r 2048) and whose tables' first batches fall at other M_r (world * M_r rows): the options where
# the tables give them (DP_OPTION_TOKENS) and on both sides of each first batch and of DOWN_TUNE_DP's PG limit, none
# off, the same bits off, both against the FP32 reference, no error bits.
DP_OPTION_TOKENS = {64: {"pipe"}, 256: {"pipe", "slim"}, 400: {"cw", "pg"}}


def _job_dp_tp_options(state):
    layer, raw, shared = state.get(DP_SHAPE)
    world = SHAPES[DP_SHAPE]["world"]
    group = state.tp[world][0]
    edges = _option_edges(layer, dp=True)
    tokens = set(DP_OPTION_TOKENS) | {m for _, a, b in edges for m in (a, b)}
    rows = [{"kind": "edges", "edges": edges}]
    for m in sorted(tokens):
        full = _dp_full(state, m, 3)
        on, off = set(), set()
        layer._seen.clear()  # a first call's wait bound: either run may compile
        with _option_probes(on):
            y = layer.forward(*_dp_mine(state, full)).clone()
        path = ">".join(layer.last_path)
        want = _want(layer, world * m, dp=True)
        layer._seen.clear()
        with _options_off(), _option_probes(off):
            y_off = layer.forward(*_dp_mine(state, full))
        ref = _dp_reference(state, raw, shared, full)
        rows.append(
            dict(
                kind="case",
                M=m,
                path=path,
                want=want,
                got=_got(path),
                on=sorted(on),
                off=sorted(off),
                same=torch.equal(y, y_off),
                ok_off=check(y_off, ref)["ok"],
                inputs_identical=all(_identical(t, group) for t in full),
                **check(y, ref),
            )
        )
    rows.append({"kind": "end", "bits": layer.poll_errors()})
    return rows


def test_dp_tp_options(pool):
    rows = _rank_rows(pool.run("dp_tp_options", timeout=1800))
    cases = [r for r in rows if r["kind"] == "case"]
    _assert_dp_verified(cases)
    _assert_dp_paths(cases)
    edges = next(r["edges"] for r in rows if r["kind"] == "edges")
    assert {e[0] for e in edges} == {"sg1152", "pg"}, edges
    _assert_options(cases, DP_OPTION_TOKENS, edges, None, None)
    end = [r for r in rows if r["kind"] == "end"]
    assert len(end) == POOL_WORLD and all(r["bits"] == 0 for r in end), end


# --- D.16 the prefill Down_tp's route-row arithmetic in the ag_rs mode ------------------------------------------------
# Why: as 2.18 for the ag_rs mode, where STREAM_SPEC_DP adds XS to DeepSeek-V4.1 TP4's RTA and the tokens' home ranks
# own the sums (OWN_HOME): the basic tests and the benchmark run ds_dp4 with the tables' fields only, and no other
# test runs a Qwen layer in the ag_rs mode. M_r 1024 (the prefill Down_tp) of ds_dp4 and of the tp4 layer in the
# ag_rs mode (its weights, a layer of its own), twice with the tables' fields and twice with RTA / XS off, on the
# same inputs: RTA and XS on (both shapes), none off, other bits than off, both against this rank's rows of the FP32
# reference and the same bits twice, the precision within ROUTE_ROWS_SLACK of off's, no error bits.
DP_ROUTE_ROWS = {DP_SHAPE: (1024, (1, 1)), "tp4": (1024, (1, 1))}


def _job_dp_route_rows(state):
    from aiter.ops.flydsl.mega_moe_tp_gfx942 import MegaMoeTPGfx942

    rows = []
    for shape, (m, _) in DP_ROUTE_ROWS.items():
        world = SHAPES[shape]["world"]
        mine = slice(state.rank * m, (state.rank + 1) * m)
        own = None
        if SHAPES[shape].get("mode") == "ag_rs":
            layer, raw, shared = state.get(shape)
        else:  # a layer of the shape in the ag_rs mode
            raw, shared = state.weights(shape)
            group, cpu = state.tp[world]
            own = layer = MegaMoeTPGfx942(
                make_config(shape, state.rank, comm_mode="ag_rs", max_local_tokens=m),
                **to_megamoe_layout(raw),
                **shared_kwargs(shared),
                group=group,
                device=state.device,
                cpu_group=cpu,
            )
        try:
            full = state.inputs(shape, world * m, 1)
            ref = _group_reference(state, shape, raw, shared, full)[mine]
            same = all(_identical(t, state.tp[world][0]) for t in full)
            runs, _ = _route_row_runs(layer, tuple(t[mine] for t in full), ref)
            rows += [dict(r, case=shape, M=m, inputs_identical=same) for r in runs]
        finally:
            if own is not None:
                own.close()
    return rows


def test_dp_route_row_arithmetic(pool):
    rows = _rank_rows(pool.run("dp_route_rows", timeout=1800))
    _assert_dp_verified(rows)
    assert {r["case"] for r in rows} == set(DP_ROUTE_ROWS), rows
    for shape, (_, want) in DP_ROUTE_ROWS.items():
        case = [r for r in rows if r["case"] == shape]
        _assert_route_rows(case, want, r"a8w4_down_prefill_bm\d+_tp_rs")


# =====================================================================================================================
# Region 3: benchmark (python <this file> [--cases ...]) -- after the last test
#
# The 51 SPEC cases {tp2, tp4, ds_layer_tp4} x M in {1, 2, 4, ..., 32768} + {48}. Cold-cache protocol: before every
# timed call a 512 MiB flush, an idle gap longer than any implementation's host issue time and a 128-byte custom
# all-reduce aligning the ranks; one call = forward + its cross-rank sum; per call the slowest rank; median of ITERS
# calls over GROUPS input groups. The implementations alternate call by call in one process:
#   mega_moe_tp_gfx942 (MF_METRIC): this implementation;
#   mega_tp_m7 (MF_REF, tp2 / tp4, the first MF_REF of those cases): M7's MegaMoeTPGfx942 (fused communication),
#       loaded from $MEGA_TP_M7_SRC (an aiter tree at tag mega-tp-a8w4-M7) by _M7Loader;
#   a8w4_shared_ar (MF_REF, every case): the tree's flydsl_moe_a8w4_ptpc and an all-reduce with the rule frozen in
#       REF_AR_RCCL_MIN_BYTES (the faster of aiter's custom all-reduce and RCCL; not imported from the
#       implementation).
# Every timed output passes the acceptance check against the FP32 reference and is bitwise identical over the ranks.
# flops per rank and call: tp2 / tp4 6 M topk H I, ds_layer_tp4 6 M H (topk I + I) (I the real per-rank inter_dim);
# bytes per rank and call: the selected experts' weights (ds_layer_tp4: and the shared expert's) in each
# implementation's own layout, x read and y written.
# =====================================================================================================================
OURS, M7, REF = "mega_moe_tp_gfx942", "mega_tp_m7", "a8w4_shared_ar"
BENCH_SHAPES = ("tp2", "tp4", "ds_layer_tp4")
M7_SHAPES = ("tp2", "tp4")
TOKENS = sorted({1 << i for i in range(16)} | {48})
CASES = [f"{shape}_m{M}" for shape in BENCH_SHAPES for M in TOKENS]
WARMUP, ITERS, GROUPS = 3, 30, 4
FLUSH_BYTES, IDLE_US = 512 << 20, 200
HBM_BYTES_PER_S, FP8_FLOPS = 5.3e12, 606e12  # MI308X
# a8w4_shared_ar's all-reduce: custom below these bytes (where should_custom_ar accepts), RCCL from there on.
REF_AR_RCCL_MIN_BYTES = {2: 6 << 20, 4: 13 << 20}
M7_ENV, M7_PACKAGE = "MEGA_TP_M7_SRC", "_mega_tp_m7"
# M7's own modules (aiter.ops.flydsl.<name>, and everything under the prefixes): always loaded from M7's files.
M7_OWN = (
    "mega_moe_tp_gfx942",
    "moe_a8w4",
    "mega_moe_tp",
    "communication_ops_host_utils",
)
M7_OWN_PREFIXES = ("kernels.moe_a8w4.", "kernels.mega_moe_tp_gfx942.")


class _M7Loader(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Imports ``M7_PACKAGE.<name>`` from ``<src>/aiter/ops/flydsl/<name>``: M7_OWN modules, packages and modules
    whose file differs from the tree's are loaded from M7's file with ``aiter.ops.flydsl.`` in their source pointing
    to M7_PACKAGE (packages are always M7's: an alias would attach M7's submodules to the tree's package; the root
    package is left empty); every other module is an alias of the tree's byte-identical module (gfx9_fp8 common /
    moe_reduce, tensor_shim, communication utils, ...), sharing its state. Imports from outside aiter.ops.flydsl
    (aiter.dist's CustomAllreduce, aiter.fused_moe's moe_sorting, ...) are the tree's.
    """

    def __init__(self, src, tree):
        self.src, self.tree, self.aliases, self.specs = Path(src), Path(tree), {}, {}

    def find_spec(self, fullname, path=None, target=None):
        if fullname != M7_PACKAGE and not fullname.startswith(M7_PACKAGE + "."):
            return None
        rel = fullname[len(M7_PACKAGE) + 1 :]
        base = self.src.joinpath(*rel.split(".")) if rel else self.src
        if (base / "__init__.py").is_file():
            return importlib.util.spec_from_file_location(
                fullname,
                base / "__init__.py",
                loader=self,
                submodule_search_locations=[str(base)],
            )
        file = base.with_suffix(".py")
        if not file.is_file():
            return None
        tree = self.tree.joinpath(*rel.split(".")).with_suffix(".py")
        own = rel in M7_OWN or rel.startswith(M7_OWN_PREFIXES)
        if not own and tree.is_file() and tree.read_bytes() == file.read_bytes():
            self.aliases[fullname] = "aiter.ops.flydsl." + rel
        return importlib.util.spec_from_file_location(fullname, file, loader=self)

    def create_module(self, spec):
        if spec.name not in self.aliases:
            return None
        module = importlib.import_module(self.aliases[spec.name])
        self.specs[spec.name] = module.__spec__
        return module

    def exec_module(self, module):
        name = module.__spec__.name
        if name in self.aliases:  # the import system replaced the tree module's spec
            module.__spec__ = self.specs[name]
            return
        if name == M7_PACKAGE:
            return
        file = module.__spec__.origin
        src = re.sub(
            r"\baiter\.ops\.flydsl\.",
            M7_PACKAGE + ".",
            Path(file).read_text(encoding="utf-8"),
        )
        exec(compile(src, file, "exec"), module.__dict__)  # noqa: S102 (M7's source)


_M7_MODULE = None


def _load_m7():
    """M7's ``mega_moe_tp_gfx942`` module (once per process), from ``$MEGA_TP_M7_SRC`` (see _M7Loader)."""
    global _M7_MODULE
    if _M7_MODULE is None:
        src = os.environ.get(M7_ENV)
        if not src:
            raise RuntimeError(
                f"{M7_ENV} is not set (an aiter tree at mega-tp-a8w4-M7)"
            )
        import aiter.ops.flydsl as tree

        loader = _M7Loader(
            Path(src) / "aiter" / "ops" / "flydsl", Path(tree.__file__).parent
        )
        sys.meta_path.insert(0, loader)
        mod = importlib.import_module(f"{M7_PACKAGE}.mega_moe_tp_gfx942")
        for name in (f"{M7_PACKAGE}.mega_moe_tp_gfx942", f"{M7_PACKAGE}.moe_a8w4"):
            origin = Path(sys.modules[name].__file__).resolve()
            assert origin.is_relative_to(loader.src.resolve()), (name, origin)
        _M7_MODULE = mod
    return _M7_MODULE


class _RefAR:
    """a8w4_shared_ar's all-reduce: aiter's CustomAllreduce below REF_AR_RCCL_MIN_BYTES[world] bytes where its
    should_custom_ar accepts the tensor, RCCL otherwise. Its 128-byte custom all-reduce also aligns the ranks before
    every timed call."""

    def __init__(self, group, cpu_group, device, world):
        from aiter.dist.device_communicators.custom_all_reduce import (
            CustomAllreduce,
            IPCBufferPool,
        )

        self.group, self.cpu_group, self.device = group, cpu_group, device
        self.min_rccl = REF_AR_RCCL_MIN_BYTES[world]
        # The pool's store keys use a per-process counter; align it, as the ranks made different pools before.
        seq = torch.tensor([IPCBufferPool._pool_seq], dtype=torch.int64)
        dist.all_reduce(seq, op=dist.ReduceOp.MAX, group=cpu_group)
        IPCBufferPool._pool_seq = int(seq.item())
        self.ca = CustomAllreduce(group=cpu_group, device=device)
        assert not self.ca.disabled, "custom all-reduce disabled"
        self.tiny = torch.ones(64, dtype=torch.bfloat16, device=device)
        self.last = None

    def __call__(self, y):
        if y.numel() * y.element_size() < self.min_rccl and self.ca.should_custom_ar(y):
            self.last = CA
            return self.ca.custom_all_reduce(y)
        self.last = RCCL
        dist.all_reduce(y, group=self.group)
        return y

    def barrier(self):
        self.ca.custom_all_reduce(self.tiny)

    def close(self):
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.cpu_group)
        self.ca.close()


def _weight_bytes(weights):
    """(bytes per routed expert, bytes of the shared expert) of a prepared weight object, from its tensor fields
    (``shared_*``: the shared expert)."""
    routed = shared = 0
    for name, t in vars(weights).items():
        if isinstance(t, torch.Tensor):
            if name.startswith("shared_"):
                shared += t.numel() * t.element_size()
            else:
                routed += t.numel() * t.element_size()
    return routed / weights.experts, shared


def _cycles_per_us():
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
        enable_timing=True
    )
    torch.cuda._sleep(1000)
    start.record()
    torch.cuda._sleep(1_000_000)
    end.record()
    torch.cuda.synchronize()
    return 1_000_000 / (start.elapsed_time(end) * 1e3)


def _host_us(fn, cycles_per_us):
    """Median host time to issue one call, with the GPU idle long enough that the queue never pushes back."""
    times = []
    for i in range(5):
        torch.cuda._sleep(int(20_000 * cycles_per_us))
        began = time.perf_counter()
        fn(i % GROUPS)
        times.append((time.perf_counter() - began) * 1e6)
        torch.cuda.synchronize()
    return statistics.median(times)


def _q(values, q):
    v = sorted(values)
    return v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))]


def _job_bench_setup(state, shape):
    state.release()
    if not state.member(shape):
        return None
    from aiter.ops.flydsl import moe_a8w4

    began = time.time()
    s = SHAPES[shape]
    state.layers[shape] = state.build(shape)
    _, raw, shared = state.layers[shape]
    group, cpu = state.tp[s["world"]]
    bench = state.bench = {
        "shape": shape,
        "m7": None,
        "ar": _RefAR(group, cpu, state.device, s["world"]),
        "ref": moe_a8w4.prepare_moe_a8w4_ptpc_weight(
            raw["w1"],
            raw["w1_scale"],
            raw["w2"],
            raw["w2_scale"],
            **shared_kwargs(shared),
        ),
        "cycles": _cycles_per_us(),
        "flush": torch.empty(
            FLUSH_BYTES // 4, dtype=torch.float32, device=state.device
        ),
    }
    m7_file = ""
    if shape in M7_SHAPES:
        m7 = _load_m7()
        bench["m7"] = m7.MegaMoeTPGfx942(
            m7.MegaMoeTPConfig(**config_args(shape, state.rank)),
            **to_megamoe_layout(raw),
            group=group,
            device=state.device,
            cpu_group=cpu,
        )
        m7_file = m7.__file__
    torch.cuda.synchronize(state.device)
    return {
        "took": round(time.time() - began, 1),
        "m7": m7_file,
        "cycles_per_us": round(bench["cycles"], 1),
    }


def _job_bench(state, case, warmup, iters):
    shape, M = parse_case(case)
    if not state.member(shape):
        return None
    bench = state.bench
    if bench is None or bench["shape"] != shape:
        raise RuntimeError(f"bench_setup({shape!r}) has not run")
    from aiter.ops.flydsl import moe_a8w4

    s, dev = SHAPES[shape], state.device
    layer, raw, shared = state.layers[shape]
    group, cpu = state.tp[s["world"]]
    ar, m7, ref_w, H, k = bench["ar"], bench["m7"], bench["ref"], s["H"], s["topk"]
    groups = [state.inputs(shape, M, g) for g in range(GROUPS)]
    bufs = [
        torch.empty((M, H), dtype=torch.bfloat16, device=dev) for _ in range(GROUPS)
    ]

    def ref(g):
        x, tw, ids = groups[g]
        moe_a8w4.flydsl_moe_a8w4_ptpc(
            x, ref_w, tw, ids, output=bufs[g], swiglu_limit=s["limit"] or 0.0
        )
        return ar(bufs[g])

    impls, weights = {OURS: lambda g: layer.forward(*groups[g])}, {OURS: layer._weights}
    if m7 is not None:
        impls[M7], weights[M7] = (lambda g: m7.forward(*groups[g])), m7._weights
    impls[REF], weights[REF] = ref, ref_w

    def path_of(impl):
        if impl == OURS:
            return ">".join(layer.last_path)
        if impl == M7:
            return ">".join(m7.last_path)
        return ">".join([*moe_a8w4.last_path, ar.last])

    last, paths = {n: [None] * GROUPS for n in impls}, {}
    dist.barrier(group=cpu)
    for i in range(warmup):
        for impl, fn in impls.items():
            ar.barrier()
            last[impl][i % GROUPS] = fn(i % GROUPS)
            paths.setdefault(impl, path_of(impl))
        torch.cuda.synchronize(dev)
        dist.barrier(group=cpu)
    host = {
        impl: _host_us(
            lambda g, fn=fn, impl=impl: (
                ar.barrier(),
                last[impl].__setitem__(g, fn(g)),
            ),
            bench["cycles"],
        )
        for impl, fn in impls.items()
    }
    idle = torch.tensor([max(IDLE_US, 2 * max(host.values()))], dtype=torch.float64)
    dist.all_reduce(idle, op=dist.ReduceOp.MAX, group=cpu)
    idle_us = float(idle.item())
    sleep_cycles = int(idle_us * bench["cycles"])
    torch.cuda.synchronize(dev)
    dist.barrier(group=cpu)
    events = {impl: [] for impl in impls}
    for i in range(iters):
        g = i % GROUPS
        for impl, fn in impls.items():
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
            bench["flush"].zero_()
            torch.cuda._sleep(sleep_cycles)
            ar.barrier()
            start.record()
            last[impl][g] = fn(g)
            end.record()
            events[impl].append((start, end))
    torch.cuda.synchronize(dev)

    res = {}
    for impl, pairs in events.items():
        mine = torch.tensor(
            [a.elapsed_time(b) * 1e3 for a, b in pairs], dtype=torch.float64, device=dev
        )
        every = [torch.empty_like(mine) for _ in range(s["world"])]
        dist.all_gather(every, mine, group=group)
        worst = torch.stack(every).max(0).values.tolist()
        per_expert, shared_bytes = _weight_bytes(weights[impl])
        res[impl] = {
            "us": statistics.median(worst),
            "p10": _q(worst, 0.1),
            "p90": _q(worst, 0.9),
            "rank0_us": statistics.median(every[0].tolist()),
            "path": paths[impl],
            "host_us": host[impl],
            "ok": True,
            "identical": True,
            "inputs_identical": True,
            "calc_diff": 0.0,
            "err_ratio": 0.0,
            "error_flag": 0,
            "bytes": statistics.mean(
                ids[:, :k].unique().numel() * per_expert + shared_bytes + M * H * 2 * 2
                for _, _, ids in groups
            ),
        }
    for impl, obj in ((OURS, layer), (M7, m7)):
        if impl in res:
            res[impl]["error_flag"] = max(
                int(obj.error_flag().abs().max().item()), int(obj.poll_errors())
            )
    # every timed output: the FP32 reference summed over the group, bitwise identity over the ranks
    for g, inputs in enumerate(groups):
        ref_y = _group_reference(state, shape, raw, shared, inputs)
        same_inputs = all(_identical(t, group) for t in inputs)
        for impl in impls:
            st, r = res[impl], check(last[impl][g], ref_y)
            st["ok"] = st["ok"] and bool(r["ok"])
            st["calc_diff"] = max(st["calc_diff"], r["calc_diff"])
            st["err_ratio"] = max(st["err_ratio"], r["err_ratio"])
            st["identical"] = st["identical"] and _identical(last[impl][g], group)
            st["inputs_identical"] = st["inputs_identical"] and same_inputs
        del ref_y
    inter = (k + 1) * s["I"] if s["shared"] else k * s["I"]
    return {
        "case": case,
        "flops": 6 * M * H * inter,
        "idle_us": idle_us,
        "impls": res,
    }


def _report(case, r, failures):
    shape, M = parse_case(case)
    s, flops, impls = SHAPES[shape], r["flops"], r["impls"]
    ours = impls[OURS]

    def good(st):
        return (
            st["ok"]
            and st["identical"]
            and st["inputs_identical"]
            and not st["error_flag"]
        )

    def util(st):
        t = st["us"] * 1e-6
        bw, fl = st["bytes"] / t, flops / t
        return (
            f"{bw / 1e12:.2f}TB/s({bw / HBM_BYTES_PER_S * 100:.1f}%),"
            f"{fl / 1e12:.1f}TFLOPS({fl / FP8_FLOPS * 100:.1f}%)"
        )

    if good(ours):
        print(
            f"MF_METRIC case={case} value={ours['us']:.2f} unit=us flops={flops} bytes={ours['bytes']:.0f}",
            flush=True,
        )
    else:
        failures.append(case)
        print(f"FAIL case={case} impl={OURS} {ours}", flush=True)
    for impl in (M7, REF):  # mf keeps the first MF_REF impl of a case: M7 first
        if impl not in impls:
            continue
        st, extra = impls[impl], ""
        if not good(st):
            extra = " ok=0"
            failures.append(f"{case}:{impl}")
            print(f"FAIL case={case} impl={impl} {st}", flush=True)
        print(
            f"MF_REF case={case} impl={impl} value={st['us']:.2f} unit=us flops={flops} bytes={st['bytes']:.0f} "
            f"ratio={ours['us'] / st['us']:.3f}{extra}",
            flush=True,
        )
    w = s["world"]
    # bytes a rank sends (and receives) in a ring-equivalent all-reduce
    xgmi = 2 * (w - 1) / w * M * s["H"] * 2
    times = " ".join(
        f"{impl}={st['us']:.2f}us(p10={st['p10']:.2f},p90={st['p90']:.2f},rank0={st['rank0_us']:.2f},"
        f"{util(st)})"
        for impl, st in impls.items()
    )
    ratios = " ".join(
        f"ratio_{impl}={ours['us'] / st['us']:.3f}"
        for impl, st in impls.items()
        if impl != OURS
    )
    refs = " ".join(
        f"path_{impl}={st['path']}" for impl, st in impls.items() if impl != OURS
    )
    host = ",".join(f"{impl}:{st['host_us']:.0f}" for impl, st in impls.items())
    print(
        f"INFO case={case} I={s['I']} path={ours['path']} {times} {ratios} "
        f"check=calc_diff:{ours['calc_diff']:.2e},err_ratio:{ours['err_ratio'] * 100:.2f}%,"
        f"identical:{int(ours['identical'])},inputs_identical:{int(ours['inputs_identical'])},"
        f"error_flag:{ours['error_flag']} xgmi_bytes={xgmi:.0f} xgmi_GBps={xgmi / ours['us'] / 1e3:.1f} "
        f"host_us={host} idle_us={r['idle_us']:.0f} {refs}",
        flush=True,
    )


# --- DP cases: ds_dp4 (comm_mode ag_rs) x M_r in {1, 2, 4, ..., 8192} + {12}, after the 51 AR cases -------------------
# The same protocol; one call = forward of this rank's M_r tokens (all-gather, the layer on all world * M_r rows,
# reduce-scatter), per call the slowest rank. Inputs: the whole batch (world * M_r real tokens) generated on rank 0 and
# broadcast, rank r passes its rows [r * M_r, (r + 1) * M_r). The implementations alternate call by call:
#   mega_moe_tp_gfx942 (MF_METRIC): this implementation, comm_mode ag_rs;
#   a8w4_shared_agrs (MF_REF, the only one): the tree's flydsl_moe_a8w4_ptpc on the gathered rows between an all-gather
#       and a reduce-scatter with the rules frozen in REF_AG_RCCL_MIN_BYTES / REF_RS_RCCL_MIN_BYTES (the faster of
#       aiter's custom collectives and RCCL; not imported from the implementation).
# Every timed output passes the acceptance check against this rank's rows of the FP32 reference (the group's sum over
# the whole batch); this implementation's second call on each input group gives bitwise the same output (the
# reference's is printed on the INFO line, not required: the tree's single-GPU op may add atomically in its streaming
# tier, e.g. moe-a8w4-roofline's streaming Down at 16-1536 rows per rank). flops per rank and call:
# 6 (world M_r) H (topk I + I); bytes per rank and call: the weights of the experts the whole batch selects and the
# shared expert's in each implementation's own layout, x_local read and y written.
DP_REF = "a8w4_shared_agrs"
DP_TOKENS = sorted({1 << i for i in range(14)} | {12})
DP_CASES = [f"{DP_SHAPE}_m{m}" for m in DP_TOKENS]
# a8w4_shared_agrs's all-gather: one custom_all_gatherv of x and the routing below these bytes of x per rank (where it
# takes them), else RCCL for x and the custom gather (RCCL where it declines) for the routing; its reduce-scatter:
# custom below these bytes of partials (where should_custom_rs accepts), RCCL from there on.
REF_AG_RCCL_MIN_BYTES = {4: 6 << 20}
REF_RS_RCCL_MIN_BYTES = {4: 26 << 20}


class _RefAGRS(_RefAR):
    """a8w4_shared_agrs's collectives on ``_RefAR``'s custom communicator (whose 128-byte all-reduce also aligns the
    ranks before every timed call)."""

    def __init__(self, group, cpu_group, device, world):
        super().__init__(group, cpu_group, device, world)
        self.world = world
        self.min_rccl_ag = REF_AG_RCCL_MIN_BYTES[world]
        self.min_rccl_rs = REF_RS_RCCL_MIN_BYTES[world]
        self.last_ag = self.last_rs = None

    def all_gather(self, x, ids, tw):
        m, world = x.shape[0], self.world
        if x.numel() * x.element_size() < self.min_rccl_ag:
            got = self.ca.custom_all_gatherv([x, ids, tw])
            if got is not None:
                self.last_ag = AG_CA
                return tuple(got)
        xs = x.new_empty((world * m, x.shape[1]))
        dist.all_gather_into_tensor(xs, x, group=self.group)
        got = self.ca.custom_all_gatherv([ids, tw])
        if got is None:
            k = ids.shape[1]
            every = ids.new_empty((world * m, 2 * k))
            packed = torch.cat([ids, tw.view(torch.int32)], dim=1)
            dist.all_gather_into_tensor(every, packed, group=self.group)
            got = (
                every[:, :k].contiguous(),
                every[:, k:].contiguous().view(torch.float32),
            )
        self.last_ag = AG_RCCL
        return (xs, *got)

    def reduce_scatter(self, part, out):
        nbytes = part.numel() * part.element_size()
        if nbytes < self.min_rccl_rs and self.ca.should_custom_rs(part, 0):
            self.ca.custom_reduce_scatter(part, out, 0)
            self.last_rs = RS_CA
        else:
            dist.reduce_scatter_tensor(out, part, group=self.group)
            self.last_rs = RS_RCCL
        return out


def _job_bench_dp_setup(state):
    state.release()
    if not state.member(DP_SHAPE):
        return None
    from aiter.ops.flydsl import moe_a8w4

    began = time.time()
    s = SHAPES[DP_SHAPE]
    state.layers[DP_SHAPE] = state.build(DP_SHAPE)
    _, raw, shared = state.layers[DP_SHAPE]
    group, cpu = state.tp[s["world"]]
    bench = state.bench = {
        "shape": DP_SHAPE,
        "m7": None,
        "ar": _RefAGRS(group, cpu, state.device, s["world"]),
        "ref": moe_a8w4.prepare_moe_a8w4_ptpc_weight(
            raw["w1"],
            raw["w1_scale"],
            raw["w2"],
            raw["w2_scale"],
            **shared_kwargs(shared),
        ),
        "cycles": _cycles_per_us(),
        "flush": torch.empty(
            FLUSH_BYTES // 4, dtype=torch.float32, device=state.device
        ),
    }
    torch.cuda.synchronize(state.device)
    return {
        "took": round(time.time() - began, 1),
        "cycles_per_us": round(bench["cycles"], 1),
    }


def _job_bench_dp(state, case, warmup, iters):
    shape, m = parse_case(case)
    if not state.member(shape):
        return None
    bench = state.bench
    if shape != DP_SHAPE or bench is None or bench["shape"] != shape:
        raise RuntimeError(f"bench_dp_setup has not run for {case!r}")
    from aiter.ops.flydsl import moe_a8w4

    s, dev = SHAPES[shape], state.device
    layer, raw, shared = state.layers[shape]
    group, cpu = state.tp[s["world"]]
    comm, ref_w, H, k, world = bench["ar"], bench["ref"], s["H"], s["topk"], s["world"]
    fulls = [_dp_full(state, m, g) for g in range(GROUPS)]
    groups = [_dp_mine(state, full) for full in fulls]
    parts = [
        torch.empty((world * m, H), dtype=torch.bfloat16, device=dev)
        for _ in range(GROUPS)
    ]
    outs = [
        torch.empty((m, H), dtype=torch.bfloat16, device=dev) for _ in range(GROUPS)
    ]

    def ref(g):
        x, tw, ids = groups[g]
        xs, ids_all, tw_all = comm.all_gather(x, ids, tw)
        moe_a8w4.flydsl_moe_a8w4_ptpc(
            xs,
            ref_w,
            tw_all,
            ids_all,
            output=parts[g],
            swiglu_limit=s["limit"] or 0.0,
        )
        return comm.reduce_scatter(parts[g], outs[g])

    impls = {OURS: lambda g: layer.forward(*groups[g]), DP_REF: ref}
    weights = {OURS: layer._weights, DP_REF: ref_w}

    def path_of(impl):
        if impl == OURS:
            return ">".join(layer.last_path)
        return ">".join([comm.last_ag, *moe_a8w4.last_path, comm.last_rs])

    last, paths = {n: [None] * GROUPS for n in impls}, {}
    dist.barrier(group=cpu)
    for i in range(warmup):
        for impl, fn in impls.items():
            comm.barrier()
            last[impl][i % GROUPS] = fn(i % GROUPS)
            paths.setdefault(impl, path_of(impl))
        torch.cuda.synchronize(dev)
        dist.barrier(group=cpu)
    host = {
        impl: _host_us(
            lambda g, fn=fn, impl=impl: (
                comm.barrier(),
                last[impl].__setitem__(g, fn(g)),
            ),
            bench["cycles"],
        )
        for impl, fn in impls.items()
    }
    idle = torch.tensor([max(IDLE_US, 2 * max(host.values()))], dtype=torch.float64)
    dist.all_reduce(idle, op=dist.ReduceOp.MAX, group=cpu)
    idle_us = float(idle.item())
    sleep_cycles = int(idle_us * bench["cycles"])
    torch.cuda.synchronize(dev)
    dist.barrier(group=cpu)
    events = {impl: [] for impl in impls}
    for i in range(iters):
        g = i % GROUPS
        for impl, fn in impls.items():
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
            bench["flush"].zero_()
            torch.cuda._sleep(sleep_cycles)
            comm.barrier()
            start.record()
            last[impl][g] = fn(g)
            end.record()
            events[impl].append((start, end))
    torch.cuda.synchronize(dev)

    res = {}
    for impl, pairs in events.items():
        mine = torch.tensor(
            [a.elapsed_time(b) * 1e3 for a, b in pairs], dtype=torch.float64, device=dev
        )
        every = [torch.empty_like(mine) for _ in range(world)]
        dist.all_gather(every, mine, group=group)
        worst = torch.stack(every).max(0).values.tolist()
        per_expert, shared_bytes = _weight_bytes(weights[impl])
        res[impl] = {
            "us": statistics.median(worst),
            "p10": _q(worst, 0.1),
            "p90": _q(worst, 0.9),
            "rank0_us": statistics.median(every[0].tolist()),
            "path": paths[impl],
            "host_us": host[impl],
            "ok": True,
            "repeatable": True,
            "inputs_identical": True,
            "calc_diff": 0.0,
            "err_ratio": 0.0,
            "error_flag": 0,
            "bytes": statistics.mean(
                ids[:, :k].unique().numel() * per_expert + shared_bytes + m * H * 2 * 2
                for _, _, ids in fulls
            ),
        }
    res[OURS]["error_flag"] = max(
        int(layer.error_flag().abs().max().item()), int(layer.poll_errors())
    )
    # every timed output: this rank's rows of the FP32 reference; then a second call on the same inputs
    for g, full in enumerate(fulls):
        ref_y = _dp_reference(state, raw, shared, full)
        same_inputs = all(_identical(t, group) for t in full)
        for impl, fn in impls.items():
            st, y = res[impl], last[impl][g].clone()
            r = check(y, ref_y)
            st["ok"] = st["ok"] and bool(r["ok"])
            st["calc_diff"] = max(st["calc_diff"], r["calc_diff"])
            st["err_ratio"] = max(st["err_ratio"], r["err_ratio"])
            st["inputs_identical"] = st["inputs_identical"] and same_inputs
            st["repeatable"] = st["repeatable"] and torch.equal(fn(g), y)
        del ref_y
    return {
        "case": case,
        "flops": 6 * world * m * H * (k + 1) * s["I"],
        "idle_us": idle_us,
        "impls": res,
    }


def _report_dp(case, r, failures):
    shape, m = parse_case(case)
    s, flops, impls = SHAPES[shape], r["flops"], r["impls"]
    ours, ref = impls[OURS], impls[DP_REF]

    def good(st, repeatable=True):
        return (
            st["ok"]
            and (st["repeatable"] or not repeatable)
            and st["inputs_identical"]
            and not st["error_flag"]
        )

    def util(st):
        t = st["us"] * 1e-6
        bw, fl = st["bytes"] / t, flops / t
        return (
            f"{bw / 1e12:.2f}TB/s({bw / HBM_BYTES_PER_S * 100:.1f}%),"
            f"{fl / 1e12:.1f}TFLOPS({fl / FP8_FLOPS * 100:.1f}%)"
        )

    if good(ours):
        print(
            f"MF_METRIC case={case} value={ours['us']:.2f} unit=us flops={flops} bytes={ours['bytes']:.0f}",
            flush=True,
        )
    else:
        failures.append(case)
        print(f"FAIL case={case} impl={OURS} {ours}", flush=True)
    extra = ""
    if not good(ref, repeatable=False):
        extra = " ok=0"
        failures.append(f"{case}:{DP_REF}")
        print(f"FAIL case={case} impl={DP_REF} {ref}", flush=True)
    print(
        f"MF_REF case={case} impl={DP_REF} value={ref['us']:.2f} unit=us flops={flops} bytes={ref['bytes']:.0f} "
        f"ratio={ours['us'] / ref['us']:.3f}{extra}",
        flush=True,
    )
    w = s["world"]
    # bytes a rank sends (and receives): the all-gather of x and the reduce-scatter of the partials, BF16
    xgmi = 2 * (w - 1) * m * s["H"] * 2
    times = " ".join(
        f"{impl}={st['us']:.2f}us(p10={st['p10']:.2f},p90={st['p90']:.2f},rank0={st['rank0_us']:.2f},"
        f"{util(st)})"
        for impl, st in impls.items()
    )
    host = ",".join(f"{impl}:{st['host_us']:.0f}" for impl, st in impls.items())
    print(
        f"INFO case={case} I={s['I']} path={ours['path']} {times} ratio_{DP_REF}={ours['us'] / ref['us']:.3f} "
        f"check=calc_diff:{ours['calc_diff']:.2e},err_ratio:{ours['err_ratio'] * 100:.2f}%,"
        f"repeatable:{int(ours['repeatable'])},inputs_identical:{int(ours['inputs_identical'])},"
        f"error_flag:{ours['error_flag']} xgmi_bytes={xgmi:.0f} xgmi_GBps={xgmi / ours['us'] / 1e3:.1f} "
        f"host_us={host} idle_us={r['idle_us']:.0f} path_{DP_REF}={ref['path']} "
        f"repeatable_{DP_REF}={int(ref['repeatable'])}",
        flush=True,
    )


def _bench_main(argv=None):
    parser = argparse.ArgumentParser(
        description="MegaMoeTPGfx942 benchmark: SPEC cases, cold-cache protocol, slowest rank; references "
        f"{M7} (tp2 / tp4, from ${M7_ENV}), {REF} and {DP_REF} ({DP_SHAPE}, comm_mode ag_rs)"
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=CASES + DP_CASES,
        default=CASES + DP_CASES,
        metavar="CASE",
    )
    parser.add_argument("--iters", type=int, default=ITERS)
    parser.add_argument("--warmup", type=int, default=WARMUP)
    args = parser.parse_args(argv)
    if args.warmup < 1 or args.iters < 1:
        parser.error("--warmup and --iters must be >= 1")
    if not os.environ.get(M7_ENV) and any(
        parse_case(c)[0] in M7_SHAPES for c in args.cases
    ):
        parser.error(f"{M7_ENV} must name M7's aiter tree for the {M7} reference")
    began = time.time()
    print(
        f"INFO seed={SEED} warmup={args.warmup} iters={args.iters} groups={GROUPS} flush_bytes={FLUSH_BYTES} "
        f"m7_src={os.environ.get(M7_ENV, '')} ref_ar_rccl_min_bytes={REF_AR_RCCL_MIN_BYTES} "
        f"cases={len(args.cases)}",
        flush=True,
    )
    failures = []
    p = _Pool()
    try:
        gfx = p.start()
        if gfx != "gfx942":
            raise SystemExit(f"MegaMoeTPGfx942 runs on gfx942 only (found {gfx})")
        for shape in BENCH_SHAPES:
            names = [c for c in args.cases if parse_case(c)[0] == shape]
            if not names:
                continue
            setup = p.run("bench_setup", shape=shape)[0]
            print(f"INFO setup shape={shape} {setup}", flush=True)
            for case in names:
                t0 = time.time()
                _report(
                    case,
                    p.run("bench", case=case, warmup=args.warmup, iters=args.iters)[0],
                    failures,
                )
                print(f"INFO case={case} took={time.time() - t0:.0f}s", flush=True)
        dp_names = [c for c in args.cases if c in DP_CASES]
        if dp_names:
            print(
                f"INFO dp ref={DP_REF} ref_ag_rccl_min_bytes={REF_AG_RCCL_MIN_BYTES} "
                f"ref_rs_rccl_min_bytes={REF_RS_RCCL_MIN_BYTES} cases={len(dp_names)}",
                flush=True,
            )
            setup = p.run("bench_dp_setup")[0]
            print(f"INFO setup shape={DP_SHAPE} {setup}", flush=True)
            for case in dp_names:
                t0 = time.time()
                _report_dp(
                    case,
                    p.run("bench_dp", case=case, warmup=args.warmup, iters=args.iters)[
                        0
                    ],
                    failures,
                )
                print(f"INFO case={case} took={time.time() - t0:.0f}s", flush=True)
        p.close()
    finally:
        p.kill()
    print(f"INFO done in {time.time() - began:.0f}s failures={failures}", flush=True)
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    _bench_main()
