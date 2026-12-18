# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Fused TP MegaMoE layer (a4w4, MXFP4, gfx950) vs torch: accuracy + perf sweep, feature
cases and SpRsNorm, each ending in a markdown summary table::

    torchrun --nproc_per_node=4 op_tests/multigpu_tests/test_mega_moe_tp.py \\
        --models m3 glm5 -t 256 512 1024 2048

Run with plain ``python3`` it relaunches itself under torchrun on up to 8 GPUs, or
skips without >= 2 gfx950 GPUs. Exits 1 if any case failed.
"""

from __future__ import annotations

import argparse
import gc
import itertools
import os
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from unittest import mock

import pandas as pd
import torch
import torch.distributed as dist

import aiter
from aiter import dtypes
from aiter.fused_moe import torch_moe_stage1, torch_moe_stage2
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.kernels.mega_moe_tp.mega_moe_tp_config import CTRL_ERR
from aiter.ops.flydsl.kernels.mega_moe_tp.sp_rs_norm import SpRsNorm
from aiter.ops.flydsl.mega_moe_tp import (
    MegaMoeTP,
    MegaMoeTPConfig,
    shuffle_weight_mega_fp8,
)
from aiter.ops.flydsl.moe_common import DEFAULT_SITUV2_BETA, DEFAULT_SITUV2_LINEAR_BETA
from aiter.ops.shuffle import shuffle_weight
from aiter.test_common import benchmark, checkAllclose, run_perftest
from aiter.utility import fp4_utils

SUPPORTED_GFX = ("gfx950",)
SEED = 123
# rel_l2 gate vs the torch reference (pass: rel_l2 <= 0.1, as op_tests/multigpu_tests/
# test_mega_moe_v2.py), for every comm format: fp8 / bf16 comm, MXFP8 all-reduce second hop
RTOL = 0.10
# the small chain (forward_small) vs torch with the chain's activation rounding: batch and
# worst row
SMALL_RTOL = 0.02
GRAPH_CALLS, PERF_ITERS, PERF_WARMUP = 10, 20, 3

QUANT_TYPE = aiter.QuantType.per_1x32
FP4 = dtypes.fp4x2
MODES = ("ag_rs", "ar")


@dataclass(frozen=True)
class ModelShape:
    name: str
    model_dim: int
    inter_dim: int
    experts: int
    topk: int
    act: aiter.ActivationType


MODELS = {
    "glm5": ModelShape("glm5", 6144, 2048, 257, 9, aiter.ActivationType.Silu),
    "dsv3": ModelShape("dsv3", 7168, 2048, 256, 8, aiter.ActivationType.Silu),
    "dsv4": ModelShape("dsv4", 7168, 3072, 384, 6, aiter.ActivationType.Silu),
    "kimi3": ModelShape("kimi3", 3584, 3072, 896, 16, aiter.ActivationType.Situv2),
    "m3": ModelShape("m3", 6144, 3072, 129, 5, aiter.ActivationType.Swiglu),
}


def situ(shape):
    if shape.act == aiter.ActivationType.Situv2:
        return DEFAULT_SITUV2_BETA, DEFAULT_SITUV2_LINEAR_BETA
    return None


class Ctx:
    def __init__(self):
        self.rank = int(os.environ["RANK"])
        self.world = int(os.environ["WORLD_SIZE"])
        local = int(os.environ.get("LOCAL_RANK", self.rank))
        torch.cuda.set_device(local)
        self.device = torch.device("cuda", local)
        dist.init_process_group("nccl", device_id=self.device)

    def all_ok(self, ok: bool) -> bool:
        t = torch.tensor([int(ok)], device=self.device)
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
        return bool(t.item())

    def per_rank(self, *vals: float) -> list[list[float]]:
        """vals of every rank, by rank."""
        t = torch.tensor(vals, dtype=torch.float64, device=self.device)
        g = [torch.empty_like(t) for _ in range(self.world)]
        dist.all_gather(g, t)
        return [x.tolist() for x in g]


def rel_l2(actual, expected) -> float:
    d = actual.float() - expected.float()
    t = torch.stack([(d * d).sum(), (expected.float() ** 2).sum()])
    dist.all_reduce(t)
    return float((t[0] / t[1]).sqrt()) if t[1] > 0 else float("nan")


def identical_across_ranks(t: torch.Tensor) -> bool:
    ref = t.clone()
    dist.broadcast(ref, src=0)
    ok = torch.tensor([int(torch.equal(ref, t))], device=t.device)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    return bool(ok.item())


@dataclass
class Weights:
    inter: int
    w1: torch.Tensor
    w1_scale: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor
    w1_ref: torch.Tensor
    w1_scale_ref: torch.Tensor
    w2_ref: torch.Tensor
    w2_scale_ref: torch.Tensor


def _quant_experts(experts, rows, cols, magnitude, seed, device, chunk_bytes=512 << 20):
    quant = aiter.get_torch_quant(QUANT_TYPE)
    chunk = max(1, min(experts, chunk_bytes // max(rows * cols * 2, 1)))
    qt = torch.empty((experts, rows, cols // 2), dtype=torch.uint8, device=device)
    scale = None
    gen = torch.Generator(device=device)
    for start in range(0, experts, chunk):
        n = min(chunk, experts - start)
        gen.manual_seed(seed + start)
        w = torch.randn(
            (n, rows, cols), dtype=dtypes.bf16, device=device, generator=gen
        )
        q, s = quant(w.mul_(magnitude), quant_dtype=FP4)
        qt[start : start + n] = q.view(n, rows, cols // 2).view(torch.uint8)
        if scale is None:
            scale = torch.empty(
                (experts * rows, s.shape[-1]), dtype=s.dtype, device=device
            )
        scale[start * rows : (start + n) * rows] = s.view(n * rows, -1)
    return qt.view(FP4), scale


def build_weights(shape: ModelShape, ctx: Ctx, seed: int) -> Weights:
    inter = shape.inter_dim // ctx.world
    H, E = shape.model_dim, shape.experts
    base = seed + 1_000_000 * ctx.rank
    w1, w1s = _quant_experts(E, 2 * inter, H, H**-0.25, base, ctx.device)
    w2, w2s = _quant_experts(E, H, inter, inter**-0.25, base + 7, ctx.device)
    return Weights(
        inter,
        shuffle_weight(w1, layout=(16, 16)),
        fp4_utils.e8m0_shuffle(w1s),
        shuffle_weight(w2, layout=(16, 16)),
        fp4_utils.e8m0_shuffle(w2s),
        w1,
        w1s,
        w2,
        w2s,
    )


def _quant_mxfp8(w):
    """MXFP8 (e4m3 + an e8m0 scale per 32) of w [N, K] -> (q fp8 [N, K], scale e8m0 [N, K / 32])"""
    N, K = w.shape
    blk = w.float().view(N, K // 32, 32)
    e = torch.ceil(torch.log2(blk.abs().amax(-1).clamp_min(1e-30) / 448.0)).clamp(
        -127, 127
    )
    q = (blk / torch.exp2(e)[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q.view(N, K), (e + 127).to(torch.uint8).view(dtypes.fp8_e8m0)


def _e8m0_f32(e):
    return torch.ldexp(torch.ones_like(e, dtype=torch.float32), e - 127)


def even_mxfp4(y):
    """The small chain's MXFP4 activation quant, dequantized, per 32 columns: the even e8m0
    (amax's exponent plus half an e2m1 ulp, minus 2, at least 1), then round to nearest even
    onto the e2m1 grid, saturating at 6."""
    g = y.view(*y.shape[:-1], -1, 32)
    amax = g.abs().amax(-1, keepdim=True)
    s = _e8m0_f32(((amax.view(torch.int32) - 0xE00000) >> 23).clamp(min=1))
    q = (g / s).abs().clamp(max=6.0).contiguous()
    edges = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=y.device)
    up = torch.tensor([0, 1, 0, 1, 0, 1, 0], device=y.device, dtype=torch.bool)
    idx = torch.searchsorted(edges, q)
    at = idx.clamp(max=6)
    idx = idx + ((idx < 7) & (q == edges[at]) & up[at]).long()  # ties to the even code
    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=y.device)
    return (grid[idx] * torch.sign(g) * s).view_as(y)


def even_mxfp8(y):
    """The small chain's MXFP8 activation quant, dequantized, per 32 columns: e8m0 =
    ceil_pow2(amax / 448) (at least 1), the values to e4m3 (saturating)."""
    g = y.view(*y.shape[:-1], -1, 32)
    u = (g.abs().amax(-1, keepdim=True) / 448.0).view(torch.int32)
    e = (u >> 23) & 255
    s = _e8m0_f32(torch.where(((u & 0x7FFFFF) != 0) & (e < 255), e + 1, e).clamp(min=1))
    q = (g / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return (q * s).view_as(y)


def build_shared(shape: ModelShape, wt: Weights, ctx: Ctx, seed: int) -> Weights:
    """The shared expert (the last one) as MXFP8, this rank's inter slice: the layer's
    tensors (shuffle_weight_mega_fp8 + e8m0_shuffle) and the torch reference's [1, ...]
    """
    H, inter = shape.model_dim, wt.inter
    gen = torch.Generator(device=ctx.device).manual_seed(
        seed + 31 + 1_000_000 * ctx.rank
    )

    def one(rows, cols, magnitude):
        w = torch.randn((rows, cols), device=ctx.device, generator=gen) * magnitude
        return _quant_mxfp8(w)

    w1, w1s = one(2 * inter, H, H**-0.25)
    w2, w2s = one(H, inter, inter**-0.25)
    return Weights(
        inter,
        shuffle_weight_mega_fp8(w1),
        fp4_utils.e8m0_shuffle(w1s),
        shuffle_weight_mega_fp8(w2),
        fp4_utils.e8m0_shuffle(w2s),
        w1[None],
        w1s,
        w2[None],
        w2s,
    )


def route(rows, shape: ModelShape, kind: str, gen: torch.Generator, device):
    E, K = shape.experts, shape.topk
    if kind == "balanced":
        start = int(torch.randint(0, E, (1,), device=device, generator=gen))
        ids = (start + torch.arange(rows * K, device=device)) % E
        score = torch.full((rows, E), -1e4, device=device)
        score.scatter_(1, ids.view(rows, K), 0.0)
        score += 1e-3 * torch.randn((rows, E), device=device, generator=gen)
    elif kind == "shared":
        # the last expert in every token's topk, the others random over the routed experts:
        # its row chunks pile up. (The routing only: the expert is MXFP4 like the others
        # unless the layer is built with the MXFP8 shared expert's weights, case_shared)
        score = torch.randn((rows, E - 1), device=device, generator=gen)
        w, ids = torch.softmax(score, dim=-1).topk(K - 1, dim=-1)
        ids = torch.cat([ids, torch.full((rows, 1), E - 1, device=device)], 1)
        w = torch.cat([w, w.new_full((rows, 1), 0.3)], 1)
        w = w / w.sum(dim=-1, keepdim=True)
        return w.float().contiguous(), ids.to(torch.int32).contiguous()
    else:
        score = torch.randn((rows, E), device=device, generator=gen)
        if kind == "hot":
            score[:, E - K :] += 100.0
        elif kind == "subset":
            # ~55% of the experts: the LB row-block count lands in its mixed split
            score[:, E * 35 // 64 :] = -1e4
    w, ids = torch.softmax(score, dim=-1).topk(K, dim=-1)
    w = w / w.sum(dim=-1, keepdim=True)
    return w.float().contiguous(), ids.to(torch.int32).contiguous()


@torch.no_grad()
def torch_partial(shape, wt: Weights, x, w, ids, a16=False, act=None):
    """a16: bf16 activations (a16w4) instead of MXFP4 ones; act: the activations (x and the
    hidden one) through this quant-dequant instead (the small chain's rounding)"""
    beta = situ(shape) or (1.0, 1.0)
    quant = aiter.get_torch_quant(QUANT_TYPE)
    if act is not None:
        a16, x = True, act(x.float()).to(x.dtype)
    a1, a1s = (x, None) if a16 else quant(x, quant_dtype=FP4)
    out1 = torch_moe_stage1(
        a1,
        wt.w1_ref,
        wt.w2_ref,
        w,
        ids,
        dtype=torch.float32 if act is not None else dtypes.bf16,
        activation=shape.act,
        quant_type=QUANT_TYPE,
        a1_scale=a1s,
        w1_scale=wt.w1_scale_ref,
        w1_bias=None,
        doweight=False,
        swiglu_limit=None,
        situ_beta=beta[0],
        situ_linear_beta=beta[1],
    )
    if act is not None:
        out1 = act(out1)
    a2, a2s = (out1, None) if a16 else quant(out1, quant_dtype=FP4)
    return torch_moe_stage2(
        a2.view(x.shape[0], w.shape[1], -1),
        wt.w1_ref,
        wt.w2_ref,
        w,
        ids,
        dtype=dtypes.bf16,
        quant_type=QUANT_TYPE,
        w2_scale=wt.w2_scale_ref,
        a2_scale=a2s,
        w2_bias=None,
        doweight=True,
    ).float()


@dataclass
class Case:
    x: torch.Tensor
    w: torch.Tensor
    ids: torch.Tensor
    ref: torch.Tensor
    ids_all: torch.Tensor | None = None


def make_case(
    shape,
    wt,
    ctx,
    mode,
    tokens,
    kind,
    seed,
    mask=0.0,
    a16=False,
    shared=None,
    edit_ids=None,
) -> Case:
    """a16: the reference on bf16 activations; shared: the last expert's MXFP8 weights
    (build_shared), its routes' reference on them; edit_ids (ag_rs): applied to this
    rank's routing ids"""
    m = tokens // ctx.world
    if mode == "ag_rs":
        gen = torch.Generator(device=ctx.device).manual_seed(seed + 7919 * ctx.rank)
        x = torch.randn(
            (m, shape.model_dim), dtype=dtypes.bf16, device=ctx.device, generator=gen
        )
        w, ids = route(m, shape, kind, gen, ctx.device)
        if edit_ids is not None:
            ids = edit_ids(ids)
    else:
        gen = torch.Generator(device=ctx.device).manual_seed(seed)
        x = torch.randn(
            (tokens, shape.model_dim),
            dtype=dtypes.bf16,
            device=ctx.device,
            generator=gen,
        )
        w, ids = route(tokens, shape, kind, gen, ctx.device)
        for t in (x, w, ids):
            dist.broadcast(t, src=0)
    w_ref, ids_ref = w, ids
    if mask:
        sel = torch.rand(ids.shape, device=ctx.device, generator=gen)
        if mode != "ag_rs":
            dist.broadcast(sel, src=0)
        bad = sel < mask
        ids = torch.where(sel < mask / 2, -1, torch.where(bad, shape.experts + 3, ids))
        ids = ids.to(torch.int32).contiguous()
        w_ref = torch.where(bad, 0.0, w)
        ids_ref = torch.where(bad, 0, ids_ref).to(torch.int32)
    if edit_ids is not None:  # (out-of-range ids: masked routes)
        bad = (ids < 0) | (ids >= shape.experts)
        w_ref = torch.where(bad, 0.0, w_ref)
        ids_ref = torch.where(bad, 0, ids_ref).to(torch.int32)
    if mode == "ag_rs":
        parts = []
        for t in (x, w_ref, ids_ref):
            g = [torch.empty_like(t) for _ in range(ctx.world)]
            dist.all_gather(g, t)
            parts.append(torch.cat(g))
        full = _ref(shape, wt, *parts, a16, shared)
        dist.all_reduce(full)
        ref = full[ctx.rank * m : (ctx.rank + 1) * m]
        ids_all = parts[2]
    else:
        ref = _ref(shape, wt, x, w_ref, ids_ref, a16, shared)
        dist.all_reduce(ref)
        ids_all = ids_ref
    return Case(x.contiguous(), w, ids, ref, ids_all)


def _ref(shape, wt, x, w, ids, a16=False, shared=None):
    if shared is None:
        return torch_partial(shape, wt, x, w, ids, a16)
    # the routed experts' routes on the MXFP4 weights + the shared expert's on its MXFP8 ones
    sh = ids == shape.experts - 1
    y = torch_partial(
        shape, wt, x, torch.where(sh, 0.0, w), torch.where(sh, 0, ids), a16
    )
    w_sh = torch.where(sh, w, 0.0).sum(1, keepdim=True)
    return y + torch_partial(shape, shared, x, w_sh, torch.zeros_like(ids[:, :1]), a16)


class CaseFailure(AssertionError):
    pass


class CaseSkip(Exception):
    pass


_CAP: dict = {}


def max_local(mode: str, shape, wt) -> int:
    """the test layers' max_local_tokens: the session's, else (no big-M path for the
    shape / mode) the largest the small-batch engine alone takes (the layer's own limit,
    fit_max_local; once per model and mode)"""
    key = (shape.name, mode)
    if key not in _CAP:
        layer = new_layer(shape, wt, S.ctx, mode, S.max_local, fit_max_local=True)
        _CAP[key] = layer.max_local_tokens
        layer.close()
        del layer
        gc.collect()
        torch.cuda.empty_cache()
    return _CAP[key]


def new_layer(
    shape,
    wt,
    ctx,
    mode,
    max_local_tokens,
    comm_dtype="fp8",
    ar_gather="bf16",
    shared=None,
    **kw,
):
    beta = situ(shape)
    cfg = MegaMoeTPConfig(
        rank=ctx.rank,
        world_size=ctx.world,
        model_dim=shape.model_dim,
        inter_dim=wt.inter,
        experts=shape.experts,
        topk=shape.topk,
        max_local_tokens=max_local_tokens,
        activation=shape.act,
        beta=beta[0] if beta else None,
        linear_beta=beta[1] if beta else None,
        comm_mode=mode,
        comm_dtype=comm_dtype,
        ar_gather=ar_gather,
        **kw,
    )
    if shared is None:
        return MegaMoeTP(
            cfg,
            w1=wt.w1,
            w1_scale=wt.w1_scale,
            w2=wt.w2,
            w2_scale=wt.w2_scale,
            device=ctx.device,
        )
    n, I, H = shape.experts - 1, wt.inter, shape.model_dim  # (the routed experts)
    return MegaMoeTP(
        cfg,
        w1=wt.w1[:n],
        w1_scale=wt.w1_scale[: n * 2 * I],
        w2=wt.w2[:n],
        w2_scale=wt.w2_scale[: n * H],
        device=ctx.device,
        w1_shared=shared.w1,
        w1_shared_scale=shared.w1_scale,
        w2_shared=shared.w2,
        w2_shared_scale=shared.w2_scale,
    )


def call(layer, c: Case, out=None):
    y = layer(c.x, c.w, c.ids, out=out)
    torch.cuda.synchronize()
    flags = torch.tensor(
        [layer.poll_errors(), int(torch.isnan(y).any())], device=y.device
    )
    dist.all_reduce(flags, op=dist.ReduceOp.MAX)
    if flags[0]:
        raise CaseFailure(f"watchdog error code (max over ranks) {int(flags[0])}")
    if flags[1]:
        raise CaseFailure("NaN in output")
    return y


def check(y, c: Case, rtol=RTOL, what="fused vs torch"):
    e = rel_l2(y, c.ref)
    if not e <= rtol:
        raise CaseFailure(f"{what}: rel_l2={e:.4f} > {rtol}")
    return e


def case_varying_m(shape, wt, ctx, S, mode):
    layer = new_layer(shape, wt, ctx, mode, max_local(mode, shape, wt))
    worst = 0.0
    for m in (8, 1, 32, 1, min(64, S.max_local), 8):
        c = make_case(shape, wt, ctx, mode, m * ctx.world, "random", SEED + m)
        worst = max(worst, check(call(layer, c).clone(), c, RTOL, f"m={m}"))
    if mode == "ar":  # replicated batches that are not a multiple of tp (padded rows)
        for t in (1, ctx.world + 1):
            c = make_case(shape, wt, ctx, mode, t, "random", SEED + t)
            out = torch.empty_like(c.ref, dtype=dtypes.bf16)
            worst = max(worst, check(call(layer, c, out=out), c, RTOL, f"M={t}"))
    return worst


def case_layers(shape, wt, ctx, S, mode):
    layers = [
        new_layer(shape, wt, ctx, mode, max_local(mode, shape, wt)) for _ in range(3)
    ]
    worst = 0.0
    for rnd in range(2):
        for i, layer in enumerate(layers):
            c = make_case(shape, wt, ctx, mode, 8 * ctx.world, "random", 100 * rnd + i)
            worst = max(worst, check(call(layer, c).clone(), c, RTOL, f"layer {i}"))
        del layers[:2]
        gc.collect()
        layers += [
            new_layer(shape, wt, ctx, mode, max_local(mode, shape, wt))
            for _ in range(2)
        ]
    return worst


def case_out(shape, wt, ctx, S, mode):
    layer = new_layer(shape, wt, ctx, mode, max_local(mode, shape, wt))
    tokens = 16 * ctx.world
    c1 = make_case(shape, wt, ctx, mode, tokens, "random", 1)
    c2 = make_case(shape, wt, ctx, mode, tokens, "random", 2)
    out = torch.empty_like(c1.ref, dtype=dtypes.bf16)
    y = call(layer, c1, out=out)
    if y.data_ptr() != out.data_ptr():
        raise CaseFailure("out= was not returned")
    keep = out.clone()
    call(layer, c2)
    if not ctx.all_ok(torch.equal(out, keep)):
        raise CaseFailure("out= of call N changed by call N+1")
    return check(keep, c1, RTOL)


def case_bigm(shape, wt, ctx, S, mode, comm="fp8"):
    pad = 64
    if max_local(mode, shape, wt) < pad:
        return "skipped (max_local_tokens < 64)"
    layer = new_layer(
        shape,
        wt,
        ctx,
        mode,
        max_local(mode, shape, wt),
        comm,
        bigm_min_tokens=pad * ctx.world,
    )
    if not layer.bigm_m:
        return "skipped (no big-M path)"
    worst = 0.0
    tokens = [(pad - 1) * ctx.world, pad * ctx.world]
    if mode == "ar":
        tokens.append(pad * ctx.world + 1)
    for t in tokens:
        c = make_case(shape, wt, ctx, mode, t, "random", SEED + t)
        out = torch.empty_like(c.ref, dtype=dtypes.bf16)
        y = call(layer, c, out=out)
        if y.data_ptr() != out.data_ptr():
            raise CaseFailure(f"M={t}: out= was not returned")
        worst = max(worst, check(out, c, RTOL, f"M={t}"))
    c = make_case(shape, wt, ctx, mode, pad * ctx.world, "random", SEED)
    x, w, ids = c.x, c.w, c.ids
    H = shape.model_dim
    expect_raise(
        lambda: layer(x, w, ids, out=torch.empty_like(c.ref, dtype=torch.float16)),
        "big-M out of the wrong dtype",
    )
    expect_raise(
        lambda: layer(x, w, ids, out=torch.empty((1, 1), dtype=dtypes.bf16)),
        "big-M out of the wrong shape",
    )
    if mode == "ag_rs":
        m = x.shape[0]
        res = torch.zeros((m, H), dtype=dtypes.bf16, device=ctx.device)
        nw = torch.zeros((H,), dtype=dtypes.bf16, device=ctx.device)
        for bad, what in (
            ((res[:1], res, nw), "res_in of the wrong shape"),
            ((res, res.float(), nw), "fp32 res_out"),
            ((res, res, nw.cpu()), "norm_w on the cpu"),
            ((res.t().contiguous().t(), res, nw), "non-contiguous res_in"),
        ):
            expect_raise(lambda bad=bad: layer(x, w, ids, tail=bad), f"big-M {what}")
    # both kernels' words set: one check_errors() names both; reset() clears both
    layer.engine.error_flag().fill_(1)
    layer.bigm().error_flag().fill_(1)
    msg = ""
    try:
        layer.check_errors()
    except RuntimeError as exc:
        msg = str(exc)
    layer.reset()
    named = "big-M" in msg and "inside the kernel" in msg
    if not ctx.all_ok(named and not layer.poll_errors()):
        raise CaseFailure(f"check_errors() with both error words set: {msg!r}")
    layer.close()
    layer.close()
    return worst


def case_shared(shape, wt, ctx, S, mode):
    """The MXFP8 shared expert (the last one; the routed ones MXFP4): small-M up to 256
    tokens, the LB schedule above, then the big-M kernel; no fused tail on the small
    engine."""
    tp = ctx.world
    sh = build_shared(shape, wt, ctx, SEED)
    cap = max_local(mode, shape, wt)
    layer = new_layer(shape, wt, ctx, mode, cap, shared=sh)
    # small-M, the LB schedule right above it, and the first big-M batch (if it is set up)
    tokens = [tp, 8 * tp, 256 // tp * tp]
    tokens += [t for t in (256 // tp * tp + tp, 512) if t // tp <= cap]
    if layer.bigm_m and layer.bigm_m <= cap:
        tokens.append(layer.bigm_m * tp)
    if layer.tail_ok(256 // tp) and not layer._big(256 // tp):
        raise CaseFailure("tail_ok on the small engine with the MXFP8 shared expert")
    worst = 0.0
    for t in tokens:
        for kind in ("shared", "random"):
            c = make_case(shape, wt, ctx, mode, t, kind, SEED + t, shared=sh)
            worst = max(worst, check(call(layer, c).clone(), c, RTOL, f"M={t} {kind}"))
    layer.close()
    return worst


def case_a16(shape, wt, ctx, S, mode):
    """bf16 activations (a16w4, small-M): act_dtype "bf16", and "auto" (a16w4 below
    a16_max_tokens -- capped at the small-M limit --, a4w4 from there on)"""
    tp = ctx.world
    cap = max_local(mode, shape, wt)
    worst = 0.0
    layer = new_layer(shape, wt, ctx, mode, 256 // tp, act_dtype="bf16")
    for t in (tp, 8 * tp, 64 // tp * tp):
        for kind in ("random", "hot"):
            c = make_case(shape, wt, ctx, mode, t, kind, SEED + t, a16=True)
            worst = max(worst, check(call(layer, c).clone(), c, RTOL, f"a16 M={t}"))
    layer.close()
    layer = new_layer(shape, wt, ctx, mode, cap, act_dtype="auto", a16_max_tokens=1024)
    for t in (8 * tp, 256 // tp * tp, 256 // tp * tp + tp, 512):
        if t // tp > cap:
            continue
        a16 = layer._eng(t // tp) is layer.engine16
        # (a16w4 at most up to the small-M limit, whatever a16_max_tokens; few tokens: a16w4)
        if a16 == (t > 256) and (a16 or t == 8 * tp):
            raise CaseFailure(f"auto M={t}: a16w4 {a16}")
        c = make_case(shape, wt, ctx, mode, t, "random", SEED + t, a16=a16)
        worst = max(worst, check(call(layer, c).clone(), c, RTOL, f"auto M={t}"))
    layer.close()
    return worst


def case_bf16comm(shape, wt, ctx, S, mode):
    """bf16 comm on the few-token small-M launches the sweep's token counts do not reach:
    concentrated routings (few row chunks: the split-K launches, every (route, column group,
    piece) flag of the bf16 route rows polled), repeated: each call equal to the first.
    """
    tp = ctx.world
    layer = new_layer(shape, wt, ctx, mode, max_local(mode, shape, wt), "bf16")
    worst = 0.0
    for t in (tp, 2 * tp, 4 * tp, 16 * tp, 64 // tp * tp):
        for kind in ("hot", "subset"):
            c = make_case(shape, wt, ctx, mode, t, kind, SEED + t)
            y0 = call(layer, c).clone()
            worst = max(worst, check(y0, c, RTOL, f"M={t} {kind}"))
            same = all(torch.equal(call(layer, c), y0) for _ in range(20))
            if not ctx.all_ok(same):
                raise CaseFailure(f"M={t} {kind}: repeated calls differ")
    layer.close()
    return worst


def case_graph(shape, wt, ctx, S, mode):
    layer = new_layer(shape, wt, ctx, mode, max_local(mode, shape, wt))
    cases = [
        make_case(shape, wt, ctx, mode, 16 * ctx.world, "random", s) for s in (3, 4, 5)
    ]
    eager = [call(layer, c).clone() for c in cases]
    c = Case(cases[0].x.clone(), cases[0].w.clone(), cases[0].ids.clone(), None)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            layer(c.x, c.w, c.ids)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    dist.barrier()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = layer(c.x, c.w, c.ids)
    same = True
    for i in range(12):
        # every replay on new inputs: stale peer data would show
        k = i % len(cases)
        for dst, src in ((c.x, cases[k].x), (c.w, cases[k].w), (c.ids, cases[k].ids)):
            dst.copy_(src)
        g.replay()
        same = same and torch.equal(out, eager[k])
    torch.cuda.synchronize()
    flags = torch.tensor([layer.poll_errors(), int(not same)], device=out.device)
    dist.all_reduce(flags, op=dist.ReduceOp.MAX)
    if flags[0]:
        raise CaseFailure(f"watchdog error during graph replay: {int(flags[0])}")
    if flags[1]:
        raise CaseFailure("graph replay != eager")


def case_dynamic(shape, wt, ctx, S, mode, lb):
    # the dynamic schedule up to 256 tokens (lb: the large-batch one from 1 token up, at
    # its smallest row tile, which takes the mixed GEMM2 split); odd local token
    # counts and a narrow routing
    kw = {"lb_min": 1, "lb_mt": 3, "lb_mt_small": 3, "lb_npp": 2, "lb_q": 3}
    layer = new_layer(
        shape,
        wt,
        ctx,
        mode,
        max_local(mode, shape, wt),
        **(kw if lb else {"lb_min": 0}),
    )
    worst = 0.0
    tokens = sorted({ctx.world, 3 * ctx.world, 33 * ctx.world, S.max_tokens})
    for t in (t for t in tokens if t <= max_local(mode, shape, wt) * ctx.world):
        for kind in ("random", "subset"):
            c = make_case(shape, wt, ctx, mode, t, kind, SEED + 3 * t)
            y = call(layer, c).clone()
            worst = max(worst, check(y, c, RTOL, f"M={t} {kind}"))
    return worst


def ref_tail(y, res, nw, eps):
    # res_out = y + res; this rank's FP8 rows + per-row scales of GemmaRMSNorm(res_out)
    r = y.float() + res.float()
    xn = r * torch.rsqrt(r.pow(2).mean(-1, keepdim=True) + eps) * (nw.float() + 1.0)
    scale = xn.to(dtypes.bf16).float().abs().amax(-1).clamp_min(1e-10) / 448.0
    return r.to(dtypes.bf16), xn, scale


def case_tail(shape, wt, ctx, S):
    # fused tail, in place as ATOM calls it: tail=(res, res, w)
    layer = new_layer(shape, wt, ctx, "ag_rs", max_local("ag_rs", shape, wt), lb_min=1)
    eng = layer.engine
    t = S.max_tokens
    if not layer.tail_ok(t // ctx.world):
        return "skipped (no tail at this size)"
    c = make_case(shape, wt, ctx, "ag_rs", t, "random", 21)
    gen = torch.Generator(device=ctx.device).manual_seed(77 + ctx.rank)
    res = torch.randn(c.x.shape, generator=gen, device=ctx.device).to(dtypes.bf16)
    nw = (0.1 * torch.randn((shape.model_dim,), device=ctx.device)).to(dtypes.bf16)
    dist.broadcast(nw, src=0)
    y0 = call(layer, c).clone()
    r_ref, xn, s_ref = ref_tail(y0, res, nw, eng.tn_eps)
    gather = []
    for t_ in (xn, s_ref):
        g = [torch.empty_like(t_) for _ in range(ctx.world)]
        dist.all_gather(g, t_)
        gather.append(torch.cat(g))
    xn, s_ref = gather
    fp8 = torch.float8_e4m3fn
    q_ref = (xn.to(dtypes.bf16).float() / s_ref[:, None]).clamp(-448, 448).to(fp8)
    m = c.x.shape[0]
    own = slice(ctx.rank * m, (ctx.rank + 1) * m)
    # tn_local (the default): only this rank's rows of q / scales / bf16 rows are written
    # (at their [T, H] position); False: every rank's
    for local in (True, False):
        eng.tn_local = local
        rows = own if local else slice(None)
        xn_r, s_ref_r = xn[rows], s_ref[rows]
        e_ref = float(
            (q_ref[rows].float() * s_ref_r[:, None] - xn_r).norm() / xn_r.norm()
        )
        for bf16 in (False, True):
            r = res.clone()
            outs = layer(c.x, c.w, c.ids, tail=(r, r, nw), bf16=bf16)
            torch.cuda.synchronize()
            y, q, s = outs[:3]
            shapes_ok = q.shape[0] == s.shape[0] == m * ctx.world and (
                not bf16 or outs[3].shape[0] == m * ctx.world
            )
            q, s = q[rows], s[rows]
            e_q = float((q.view(fp8).float() * s[:, None] - xn_r).norm() / xn_r.norm())
            bad = [
                what
                for what, ok in (
                    ("watchdog", not layer.poll_errors()),
                    ("shapes [T, ...]", shapes_ok),
                    ("y", torch.equal(y, y0)),
                    ("res_out", torch.equal(r, r_ref)),
                    (f"q rel {e_q:.4f} (fp8 {e_ref:.4f})", e_q < 1.05 * e_ref),
                    ("scale", float(((s - s_ref_r).abs() / s_ref_r).max()) < 1e-2),
                    ("bf16 rows", not bf16 or rel_l2(outs[3][rows], xn_r) < 0.01),
                )
                if not ok
            ]
            if not ctx.all_ok(not bad):
                raise CaseFailure(
                    f"tail tn_local={local} bf16={bf16}: {bad or 'other rank'}"
                )
    eng.tn_local = True
    return e_q


# The regression cases' per-rank gate: checkAllclose in fp32 at the accuracy test's
# tolerances (rtol 0.1, atol 0.1 x the rank's reference RMS), at most CLOSE_MISS of each
# rank's elements outside. rel_l2 pools every rank's error and reference energy, so one
# corrupted row on one rank hides in it. At 8 rows per rank (m3, glm5, TP8): correct
# outputs <= 0.13% outside; one token's smallest route dropped 3-7%, one row 50% off ~10%.
CLOSE_MISS = 0.01


def _rank_miss(y, c) -> float:
    """the largest fraction of a rank's output elements outside the tolerances"""
    ref = c.ref.to(dtypes.fp32)
    atol = 0.1 * float(ref.pow(2).mean().sqrt())
    miss = checkAllclose(ref, y.to(dtypes.fp32), rtol=0.1, atol=atol, printLog=False)
    return _rank_max(miss)


def _check_ranks(y, c, what) -> float:
    e, miss = rel_l2(y, c.ref), _rank_miss(y, c)
    if not (e <= RTOL and miss <= CLOSE_MISS):
        raise CaseFailure(
            f"{what}: rel_l2={e:.4f}, worst rank {miss:.2%} of its elements outside "
            f"checkAllclose (max {CLOSE_MISS:.0%})"
        )
    return e


def _meta_tag(epoch):
    # communication.py's meta_tag: word 1 of a small-M routing-meta packet
    return (epoch & 0x3FFFFFFF) | 0x40000000


def _meta_collision(ids, words):
    """ids with words[w] in one route of each token, at a route index that is w mod 4
    (m * topk a multiple of 4: on every rank); values out of [0, experts) are masked routes.
    An LB launch gathers the ids into the routing-meta plane of its epoch's parity, where
    small-M's 16-byte packets have their arrival words on these routes (1: the tag, 3: the
    epoch): a small-M launch on that plane must not take them for its packets."""
    out = ids.cpu().clone()
    m, k = out.shape
    for t in range(m):
        row = out[t]
        for w, value in words.items():
            s = (w - t * k) % 4
            if s >= k:
                continue
            hit = (row == value).nonzero()
            if hit.numel():
                row[hit[0, 0]] = row[s]
            row[s] = value
    return out.to(ids.device).contiguous()


def case_smallm_after_lb(shape, wt, ctx, S):
    # A new instance runs its n-th launch at epoch n: LB at 2 and 6, small-M otherwise; 4
    # and 8 read the meta planes 2 and 6 wrote (_meta_collision). Launch 2's batch has
    # expert 4 in the packets' word 1; launch 6's the masked id 8's tag in word 1 and expert
    # 8 in word 3 (masked ids are any out-of-range value: the plane stores them as -1).
    lb_m = 128
    layer = new_layer(shape, wt, ctx, "ag_rs", lb_m, lb_min=lb_m * ctx.world)
    plan = [layer.launch_config(m) for m in (8, lb_m)]
    if not (plan[0].sm and plan[1].lb):
        layer.close()
        return f"skipped (schedules {plan})"
    lb_words = {2: {1: 4}, 6: {1: _meta_tag(8), 3: 8}}
    worst = 0.0
    for i, m in enumerate((8, lb_m, 8, 8, 8, lb_m, 8, 8)):
        words = lb_words.get(i + 1)
        edit = (lambda ids, w=words: _meta_collision(ids, w)) if words else None
        c = make_case(
            shape, wt, ctx, "ag_rs", m * ctx.world, "random", SEED + i, edit_ids=edit
        )
        try:
            y = call(layer, c)
        except CaseFailure as exc:
            raise CaseFailure(f"launch {i + 1} (M={m}): {exc}") from None
        worst = max(worst, _check_ranks(y, c, f"launch {i + 1} (M={m})"))
    layer.close()
    return worst


def case_prepare_smallm(shape, wt, ctx, S):
    # prepare runs one warm-up launch per count and tail variant; its last two (count 32's
    # tails, LB) leave their ids, i % experts at route i, in both meta planes. The forwards
    # after it run at epochs n + 1, n + 2, ...; one launch at epoch 1 mod 4 on those planes
    # finds an id equal to its epoch in its packets' arrival word: one or two warm-ups of
    # count 1 first put n + 1 or n + 2 there. Then the same small-M forward six times: the
    # reference, bitwise repeatable.
    layer = new_layer(shape, wt, ctx, "ag_rs", 128)
    counts = list(range(1, 33))
    if not layer.tail_ok(counts[-1]):
        layer.close()
        return "skipped (no fused tail at 32 local tokens)"
    n = sum(1 + 2 * layer.tail_ok(m) for m in counts)
    for _ in range({1: 2, 2: 1}.get(n % 4, 0)):
        layer.prepare([1])
    layer.prepare(counts, tail=True, tail_bf16=True)
    c = make_case(shape, wt, ctx, "ag_rs", 8 * ctx.world, "random", SEED)
    first, worst = None, 0.0
    for i in range(6):
        try:
            y = call(layer, c).clone()
        except CaseFailure as exc:
            raise CaseFailure(f"forward {i + 1} after prepare: {exc}") from None
        worst = max(worst, _check_ranks(y, c, f"forward {i + 1} after prepare"))
        first = y if first is None else first
        if not ctx.all_ok(torch.equal(y, first)):
            raise CaseFailure(
                f"forward {i + 1} after prepare: differs bitwise from forward 1 on a rank"
            )
    layer.close()
    return worst


SPRS_EPS = 1e-6
# SpRsNorm's width in every case: it needs hidden % 2048 == 0, which not every model meets
SPRS_HIDDEN = 6144
# SpRsNorm's fused router: experts, top-k, routed scaling, shared-expert weight
SPRS_ROUTER = (128, 4, 2.0, 0.5)


def sp_rs_norm_inputs(hidden, tokens, router, seed):
    """Partial sums, residual and norm weight (+ the router's gate / bias / outputs)."""
    ctx = S.ctx
    E, K = SPRS_ROUTER[:2]
    m = tokens // ctx.world
    gen = torch.Generator(device=ctx.device).manual_seed(7)
    wg = torch.randn((E, hidden), generator=gen, device=ctx.device) * hidden**-0.5 * 3
    bias = (0.05 * torch.randn((E,), generator=gen, device=ctx.device)).float()
    w = (0.1 * torch.randn((hidden,), generator=gen, device=ctx.device)).to(dtypes.bf16)
    g = torch.Generator(device=ctx.device).manual_seed(seed + ctx.rank + tokens)
    part = torch.randn((tokens, hidden), generator=g, device=ctx.device).to(dtypes.bf16)
    res = torch.randn((tokens, hidden), generator=g, device=ctx.device).to(dtypes.bf16)
    rt = None
    if router:
        ids = torch.empty((m, K + 1), dtype=torch.int32, device=ctx.device)
        tw = torch.empty((m, K + 1), dtype=torch.float32, device=ctx.device)
        rt = (wg.to(dtypes.bf16), bias, ids, tw)
    return part, res, w, rt


def sp_rs_norm_ref(inputs):
    """Collective: this rank's rows of the output, and torch's res_out and out for them."""
    ctx = S.ctx
    part, res, w, _ = inputs
    m = part.shape[0] // ctx.world
    tot = part.float()
    dist.all_reduce(tot)
    rows = slice(ctx.rank * m, (ctx.rank + 1) * m)
    h = tot[rows] + res[rows].float()
    ref = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + SPRS_EPS) * (w.float() + 1)
    return rows, h, ref


def check_sp_rs_norm(op, inputs, out, res_out):
    """rel_l2 of res_out and of out vs torch, each below 0.01 (+ the router's experts /
    weights); raises on a mismatch. Returns (the larger rel_l2, torch normed rows of this
    rank)."""
    ctx = S.ctx
    rt = inputs[3]
    E, K, scale, shared_w = SPRS_ROUTER
    rows, h, ref = sp_rs_norm_ref(inputs)
    m = rows.stop - rows.start
    e_res, e_out = rel_l2(res_out[rows], h), rel_l2(out[rows], ref)
    bad = op.poll_errors() or not (e_res < 0.01 and e_out < 0.01)
    info = f"rel_l2 res_out={e_res:.4f} out={e_out:.4f}"
    if rt is not None:
        wg, bias, ids, tw = rt
        logits = (ref.to(dtypes.bf16).float() @ wg.float().t()).to(dtypes.bf16)
        rid = torch.empty((m, K), dtype=torch.int32, device=ctx.device)
        rtw = torch.empty((m, K), dtype=torch.float32, device=ctx.device)
        aiter.topk_gating(rtw, rid, logits, bias, True, scale, score_func="sigmoid")
        same = (ids[:, :K].sort(1).values == rid.sort(1).values).all(1)
        mine = torch.gather(tw[:, :K], 1, ids[:, :K].argsort(1))
        want = torch.gather(rtw, 1, rid.argsort(1))
        e_w = ((mine - want).abs() / want.abs().clamp_min(1e-6))[same]
        # bf16 logits: near-ties may pick another expert
        st = torch.tensor([float(same.sum()), m], device=ctx.device)
        dist.all_reduce(st)
        e_w = float(e_w.max()) if e_w.numel() else 0.0
        info += f" same experts {float(st[0] / st[1]):.3f} weight err {e_w:.1e}"
        bad = bad or not (float(st[0] / st[1]) >= 0.9 and e_w <= 0.02)
        bad = bad or not bool((ids[:, K] == E).all() and (tw[:, K] == shared_w).all())
    if not ctx.all_ok(not bad):
        raise CaseFailure(f"M={m * ctx.world} router={rt is not None}: {info}")
    return max(e_res, e_out), ref


def case_masked(shape, wt, ctx, S, mode):
    layer = new_layer(shape, wt, ctx, mode, max_local(mode, shape, wt))
    c = make_case(shape, wt, ctx, mode, 16 * ctx.world, "random", 11, mask=0.2)
    e = check(call(layer, c).clone(), c, RTOL, "masked ids")
    c2 = make_case(shape, wt, ctx, mode, 16 * ctx.world, "random", 12)
    check(call(layer, c2).clone(), c2, RTOL, "next clean call")
    return e


def case_empty(shape, wt, ctx, S, mode):
    layer = new_layer(shape, wt, ctx, mode, max_local(mode, shape, wt))
    c = make_case(shape, wt, ctx, mode, 4 * ctx.world, "random", 13)
    y = call(layer, Case(c.x[:0], c.w[:0], c.ids[:0], c.ref[:0]))
    if tuple(y.shape) != (0, shape.model_dim):
        raise CaseFailure(f"m=0 returned shape {tuple(y.shape)}")
    check(call(layer, c).clone(), c, RTOL, "call after m=0")


def case_small(shape, wt, ctx, S):
    """Decode-size steps without the persistent kernel (MegaMoeTP.forward_small: the
    routed experts top-(k - 1) from its own router + the MXFP8 shared expert, a4w4): this
    rank's partial vs torch at 8 / 64 / 128 rows, and its host-side operand checks."""
    H, E, K, dev = shape.model_dim, shape.experts - 1, shape.topk - 1, ctx.device
    sh = build_shared(shape, wt, ctx, SEED)
    gen = torch.Generator(device=dev).manual_seed(SEED + 53 + ctx.rank)
    gate = torch.randn((E, H), device=dev, generator=gen) * H**-0.5
    bias = torch.randn((E,), device=dev, generator=gen) * 0.1
    small = MegaMoeTP.small_weights(
        sh.w1_ref[0], sh.w1_scale_ref, sh.w2_ref[0], sh.w2_scale_ref, gate, bias
    )
    if small is None:
        raise CaseSkip("no small chain for this shape / tp / device")
    n1, n2 = E * 2 * wt.inter, E * H
    w1_ref, w2_ref = wt.w1_ref[:E].contiguous(), wt.w2_ref[:E].contiguous()
    w1s_ref, w2s_ref = wt.w1_scale_ref[:n1], wt.w2_scale_ref[:n2]
    rt = Weights(
        wt.inter,
        shuffle_weight(w1_ref, layout=(16, 16)),
        fp4_utils.e8m0_shuffle(w1s_ref),
        shuffle_weight(w2_ref, layout=(16, 16)),
        fp4_utils.e8m0_shuffle(w2s_ref),
        w1_ref,
        w1s_ref,
        w2_ref,
        w2s_ref,
    )
    routed = (rt.w1, rt.w1_scale, rt.w2, rt.w2_scale)
    worst = 0.0
    for rows in (8, 64, 128):
        if not MegaMoeTP.small_ok(rows):
            raise CaseFailure(f"small_ok({rows}) is False with small weights built")
        x = torch.randn((rows, H), dtype=dtypes.bf16, device=dev, generator=gen)
        # the chain's router: top-(k - 1) of sigmoid + bias, the sigmoids renormalized, x 2
        sig = torch.sigmoid(x.float() @ gate.T)
        ids = (sig + bias).topk(K, dim=-1).indices
        w = sig.gather(1, ids)
        w = (w / w.sum(dim=-1, keepdim=True) * 2.0).contiguous()
        ids = ids.to(torch.int32).contiguous()
        one, zero = torch.ones_like(w[:, :1]), torch.zeros_like(ids[:, :1])
        # the chain's own activation rounding on both sides (MXFP4 routed, MXFP8 shared)
        ref = torch_partial(shape, rt, x, w, ids, act=even_mxfp4)
        ref = ref + torch_partial(shape, sh, x, one, zero, act=even_mxfp8)
        y = MegaMoeTP.forward_small(x, *routed, small, 2.0)
        torch.cuda.synchronize()
        e = rel_l2(y, ref)
        # (the worst row too: one bad row of many hides in the batch norm)
        row = (y.float() - ref).norm(dim=1) / ref.norm(dim=1)
        e_row = _rank_max(row.max().item())
        if not (e <= SMALL_RTOL and e_row <= SMALL_RTOL):
            raise CaseFailure(f"rows={rows}: rel_l2={e:.4f}, worst row {e_row:.4f}")
        worst = max(worst, e)
        # pad rows (num_valid_rows): not read, returned as zeros; the valid rows as without them
        nv = rows - 3
        x_pad = x.clone()
        x_pad[nv:] = float("nan")
        valid = torch.tensor([nv], dtype=torch.int32, device=dev)
        y_pad = MegaMoeTP.forward_small(x_pad, *routed, small, 2.0, valid)
        torch.cuda.synchronize()
        bad = int((y_pad[nv:] != 0).any()) + int(not torch.equal(y_pad[:nv], y[:nv]))
        if _rank_max(bad):
            raise CaseFailure(f"rows={rows}: num_valid_rows={nv} changed the output")
    fs = MegaMoeTP.forward_small
    expect_raise(lambda: fs(x.float(), *routed, small), "fp32 hidden states")
    expect_raise(lambda: fs(x[:7], *routed, small), "7 rows")
    expect_raise(lambda: fs(x, *routed, dict(small, gate=None)), "small without gate")
    half = rt.w1.view(E // 2, 4 * wt.inter, H // 2)  # this layer's bytes, other experts
    half.is_shuffled = True
    expect_raise(lambda: fs(x, half, *routed[1:], small), "E / 2 routed weights")
    return worst


def expect_raise(fn, what, errors=(ValueError, TypeError)):
    raised = 0
    try:
        fn()
        torch.cuda.synchronize()
    except errors:
        raised = 1
    t = torch.tensor([raised], device=torch.cuda.current_device())
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    if not t.item():
        raise CaseFailure(f"{what} was accepted (expected a host-side error)")


def case_validation(shape, wt, ctx, S):
    expect_raise(
        lambda: new_layer(shape, wt, ctx, "ag_rs", 4096, bigm_min_tokens=0),
        "max_local_tokens=4096 without the big-M path",
    )
    expect_raise(
        lambda: new_layer(
            shape, wt, ctx, "ag_rs", 64, wait_timeout_ms=0 if ctx.rank == 0 else 2000
        ),
        "wait_timeout_ms=0 on rank 0 only",
    )
    expect_raise(
        lambda: new_layer(shape, wt, ctx, "ag_rs", 64, wait_timeout_ms=1000 + ctx.rank),
        "wait_timeout_ms different on every rank",
    )
    expect_raise(
        lambda: SpRsNorm(
            SPRS_HIDDEN,
            64 * ctx.world,
            SPRS_EPS,
            device=ctx.device,
            wait_timeout_ms=1000 + ctx.rank,
        ),
        "SpRsNorm wait_timeout_ms different on every rank",
    )
    # 30 000 ms = 3e9 s_memrealtime ticks, past 2**31: the kernels take it as an int64
    layer = new_layer(
        shape, wt, ctx, "ag_rs", max_local("ag_rs", shape, wt), wait_timeout_ms=30_000
    )
    c = make_case(shape, wt, ctx, "ag_rs", 8 * ctx.world, "random", 5)
    check(call(layer, c).clone(), c, RTOL, "wait_timeout_ms=30000")
    x, w, ids = c.x, c.w, c.ids
    expect_raise(lambda: layer(x.float(), w, ids), "fp32 hidden states")
    expect_raise(
        lambda: layer(x[:, : shape.model_dim // 2].contiguous(), w, ids), "hidden size"
    )
    expect_raise(
        lambda: layer(x, w[:, :-1].contiguous(), ids[:, :-1].contiguous()), "topk"
    )
    expect_raise(lambda: layer(x, w, ids.to(torch.int16)), "int16 topk_ids")
    expect_raise(lambda: layer(x, w, ids.cpu()), "topk_ids on the cpu")
    expect_raise(
        lambda: layer(x, w, ids, out=torch.empty_like(x[:1])), "out of the wrong shape"
    )
    # only reset() clears the error word: check_errors() raises until then
    op = SpRsNorm(SPRS_HIDDEN, 64 * ctx.world, SPRS_EPS, device=ctx.device)
    for what, obj, word in (
        ("MegaMoeTP", layer, layer.engine.error_flag()),
        ("SpRsNorm", op, op.error_flag()),
    ):
        word.fill_(1)
        for again in ("", " again"):
            expect_raise(
                obj.check_errors,
                f"{what} check_errors(){again} with the error word set",
                RuntimeError,
            )
        obj.reset()
        obj.check_errors()


def case_checked(shape, wt, ctx, S):
    os.environ["AITER_MEGAMOE_TP_CHECK"] = "1"
    try:
        layer = new_layer(shape, wt, ctx, "ag_rs", max_local("ag_rs", shape, wt))
        m = 16 if ctx.rank == 0 else 8
        c = make_case(shape, wt, ctx, "ag_rs", 16 * ctx.world, "random", 14)
        expect_raise(lambda: layer(c.x[:m], c.w[:m], c.ids[:m]), "ag_rs with uneven m")
        layer = new_layer(shape, wt, ctx, "ar", max_local("ar", shape, wt))
        c = make_case(shape, wt, ctx, "ar", 8 * ctx.world, "random", 15)
        ids = c.ids.clone()
        if ctx.rank == 1:
            ids[0, 0] = (ids[0, 0] + 1) % shape.experts
        expect_raise(
            lambda: layer(c.x, c.w, ids), "ar with routing that differs across ranks"
        )
        check(call(layer, c).clone(), c, RTOL, "checked call")
    finally:
        os.environ.pop("AITER_MEGAMOE_TP_CHECK", None)


# "late rank": the wait_timeout_ms of its layers; per step the late rank and its delay,
# in limits
LATE_LIMIT_MS = 250
LATE_STEPS = ((1, 0.5), (1, 4), (1, 0.5), (0, 4), (1, 0.5), (1, 0))


def local_rel_l2(actual, expected) -> float:
    """rel_l2 of this rank's tensors (rel_l2 is over every rank's)."""
    d = actual.float() - expected.float()
    return float(d.pow(2).sum().sqrt() / expected.float().pow(2).sum().sqrt())


def rows_within(actual, expected, bound) -> bool:
    """Whether every row of this rank's actual is within relative L2 bound of the same row
    of expected; a NaN or inf fails."""
    e = expected.float()
    d = (actual.float() - e).norm(dim=-1)
    return bool((d <= bound * e.norm(dim=-1)).all())


def row_miss(actual, expected) -> float:
    """The largest fraction of one row of this rank's actual that checkAllclose finds
    outside _rank_miss's tolerances (rtol 0.1, atol 0.1 x expected's RMS)."""
    e = expected.float().reshape(-1, expected.shape[-1])
    atol = 0.1 * float(e.pow(2).mean().sqrt())
    rows = zip(e, actual.float().reshape(-1, actual.shape[-1]))
    return max(
        float(checkAllclose(r, y, rtol=0.1, atol=atol, printLog=False)) for r, y in rows
    )


def _late_want(step, late, word, ok, limits) -> str:
    """What a rank (late: the late one) missed at a step of _late_rank: "" if nothing;
    limits: its time in the call, in limits."""
    if not (word or ok):
        return "a word set or a correct output"
    if step in (1, 6):
        return "no error" if word else ""
    if not word:
        return "its word set"
    if step == 2 and not late and not 0.9 <= limits <= 1.5:
        return "an error after 0.9-1.5 limits"
    if step in (3, 4, 5) and limits > 0.5:
        return "out within half a limit"
    return ""


def _late_rank(what, ctx, make, poll, reset, word, codes=lambda: 0) -> list[str]:
    """Calls with one rank entering late (LATE_STEPS), each on new inputs (make(step): a
    collective, returns launch() and correct(output)), so an output computed from an
    earlier call's data is wrong. At every step every rank has its error word set or a
    correct output, and:

    1. rank 1 half a limit late: no error;
    2. rank 1 4 limits late: every rank's word set, the others out after 0.9-1.5 limits
       (one deadline per launch);
    3. rank 1 half a limit late, the error not cleared: every word still set, every
       rank out within half a limit (the waits on its own CTAs end with those on peers);
    4. rank 0 4 limits late: as 3 (the set words skip the others' waits on rank 0);
    5. after reset(), rank 0's word (word()) set by hand, as on a rank that sees a peer's
       timeout first; rank 1 half a limit late, the other ranks launching once their
       word is set (waited for before the call, at most a limit: a launch already
       running when it is set still waits on its peers): as 3 (rank 0's launch stores
       its word into every rank's);
    6. after reset(), on time: no error (the words are read without clearing them, so a
       reset() that leaves one set fails here).

    Prints every step's words, own error codes (codes()), outputs and seconds in the
    call; returns the failures."""
    limit = LATE_LIMIT_MS / 1000
    fails = []
    for step, (late, n) in enumerate(LATE_STEPS, 1):
        tag = f"{what} step {step} (rank {late} {n * limit:.3f} s late)"
        if step >= 5:
            reset()
        if step == 5 and ctx.rank == 0:
            word().fill_(1)
        launch, correct = make(step)
        dist.barrier()
        if ctx.rank == late:
            time.sleep(n * limit)
        if step == 5 and ctx.rank not in (0, late):
            end = time.perf_counter() + limit
            while not int(word().item()) and time.perf_counter() < end:
                time.sleep(0.001)
        t0 = time.perf_counter()
        y = launch()
        torch.cuda.synchronize()
        took = time.perf_counter() - t0
        rows = [
            (int(w), int(c), bool(ok), s)
            for w, c, ok, s in ctx.per_rank(poll(), codes(), correct(y), took)
        ]
        if ctx.rank == 0:
            print(
                f"LATE[{what}] step={step} late=r{late}:{n * limit:.3f}s "
                + " ".join(
                    f"r{r}=word:{w},codes:{c},ok:{int(ok)},s:{s:.3f}"
                    for r, (w, c, ok, s) in enumerate(rows)
                ),
                flush=True,
            )
        for r, (w, _, ok, s) in enumerate(rows):
            want = _late_want(step, r == late, w, ok, s / limit)
            if want:
                fails.append(
                    f"{tag}: rank {r} word {w}, output "
                    f"{'correct' if ok else 'wrong'}, {s:.3f} s in the call (want {want})"
                )
    return fails


def _late_rank_layer(shape, wt, ctx, mode, part, local, **kw):
    """_late_rank on one path of a layer: the part (the path's name) at local tokens
    per rank, kw its config. LL and bf16 are the dynamic schedule's paths: their layers
    are built with the small-M schedule off (AITER_MEGAMOE_TP_SMALLM=0)."""
    env = {"AITER_MEGAMOE_TP_SMALLM": "0"} if part in ("LL", "bf16") else {}
    with mock.patch.dict(os.environ, env):
        layer = new_layer(
            shape,
            wt,
            ctx,
            mode,
            max_local(mode, shape, wt),
            wait_timeout_ms=LATE_LIMIT_MS,
            **kw,
        )
    what = f"{shape.name} {mode} {part}"
    try:
        cfg = layer.launch_config(local)
        if part == "big-M":
            if cfg is not None:
                return [], f"{what}: skipped (no big-M path)"
        elif not {
            "small-M": cfg.sm,
            "small-M bf16": cfg.sm,
            "LL": cfg.ll and cfg.llr and not (cfg.lb or cfg.sm),
            "bf16": not (cfg.ll or cfg.llr or cfg.lb or cfg.sm),
            "LB": cfg.lb,
        }[part]:
            return [f"{what}: launch config {cfg} is not the {part} path"], ""
        c = make_case(shape, wt, ctx, mode, local * ctx.world, "random", 16)
        check(call(layer, c).clone(), c, RTOL, f"{what}: call before the late rank")

        def make(step):
            c = make_case(shape, wt, ctx, mode, local * ctx.world, "random", 16 + step)
            # per row: one wrong row hides in the rank's rel_l2 and, the more rows the
            # rank has, in its fraction outside (_rank_miss)
            return lambda: layer(c.x, c.w, c.ids), lambda y: (
                local_rel_l2(y, c.ref) <= RTOL and row_miss(y, c.ref) <= CLOSE_MISS
            )

        def codes():  # the small-batch engine's own timeouts
            return int(layer.engine.ctrl[CTRL_ERR].item())

        word = layer.bigm().error_flag if part == "big-M" else layer.engine.error_flag
        fails = _late_rank(what, ctx, make, layer.poll_errors, layer.reset, word, codes)
        return fails, ""
    finally:
        layer.close()


def _late_rank_sprs(shape, ctx):
    # 4 rows per CTA (one CTA per CU, 256 on MI355X), each a wait on every peer
    tokens = 1024 * ctx.world
    op = SpRsNorm(
        SPRS_HIDDEN,
        tokens,
        SPRS_EPS,
        device=ctx.device,
        wait_timeout_ms=LATE_LIMIT_MS,
    )
    inputs = sp_rs_norm_inputs(SPRS_HIDDEN, tokens, False, 3000)
    out, res_out = op(*inputs[:3])
    torch.cuda.synchronize()
    check_sp_rs_norm(op, inputs, out, res_out)

    def make(step):
        inputs = sp_rs_norm_inputs(SPRS_HIDDEN, tokens, False, 3000 + step)
        rows, h, ref = sp_rs_norm_ref(inputs)

        def correct(y):  # per row: one wrong row of the rank's 1024 hides in its rel_l2
            out, res_out = y
            ok = rows_within(res_out[rows], h, 0.01)
            return ok and rows_within(out[rows], ref, 0.01)

        return lambda: op(*inputs[:3]), correct

    what = f"{shape.name} SpRsNorm"
    return _late_rank(what, ctx, make, op.poll_errors, op.reset, op.error_flag), ""


def case_late_rank(shape, wt, ctx, S):
    """A rank enters calls late (_late_rank), with wait_timeout_ms=LATE_LIMIT_MS: per
    comm mode the small-batch kernel's small-M schedule (fp8 and bf16 comm, the default
    for these batches), the dynamic schedule's LL (fp8 LL packets) and bf16 (no LL) paths,
    the LB path and big-M, then SpRsNorm. Every part runs; the case fails with the
    failures of all of them."""
    fails, notes = [], []

    def run(part, *args, **kw):
        try:
            f, note = part(*args, **kw)
        except CaseFailure as exc:
            f, note = [str(exc)], ""
        fails.extend(f)
        notes.extend([note] if note else [])

    for mode in MODES:
        run(_late_rank_layer, shape, wt, ctx, mode, "small-M", 8)
        run(
            _late_rank_layer, shape, wt, ctx, mode, "small-M bf16", 8, comm_dtype="bf16"
        )
        run(_late_rank_layer, shape, wt, ctx, mode, "LL", 8)
        run(_late_rank_layer, shape, wt, ctx, mode, "bf16", 8, comm_dtype="bf16")
        run(_late_rank_layer, shape, wt, ctx, mode, "LB", 8, lb_min=1)
        big = 64 * ctx.world
        run(_late_rank_layer, shape, wt, ctx, mode, "big-M", 64, bigm_min_tokens=big)
    run(_late_rank_sprs, shape, ctx)
    if fails:
        raise CaseFailure(f"{len(fails)} failures: " + "; ".join(fails))
    return "; ".join(notes)


# Distributed state lives here, out of the @benchmark signatures, so the summary
# tables hold only the sweep axes.
@dataclass
class Session:
    ctx: Ctx
    max_local: int
    max_tokens: int
    weights: dict
    layers: dict


S: Session | None = None


def _rank_max(v: float) -> float:
    t = torch.tensor([float(v)], device=S.ctx.device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())


def _layer(model: str, mode: str, comm_dtype: str, ar_gather: str):
    key = (model, mode, comm_dtype, ar_gather)
    if key not in S.layers:
        S.layers[key] = new_layer(
            MODELS[model],
            S.weights[model],
            S.ctx,
            mode,
            max_local(mode, MODELS[model], S.weights[model]),
            comm_dtype,
            ar_gather,
        )
    return S.layers[key]


def _graph_us(layer, c: Case, out) -> float:
    """us per call of GRAPH_CALLS back-to-back calls replayed in one CUDA graph (the
    way ATOM runs it), the slowest rank's time."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            layer(c.x, c.w, c.ids, out=out)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    dist.barrier()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(GRAPH_CALLS):
            layer(c.x, c.w, c.ids, out=out)
    torch.cuda.synchronize()
    dist.barrier()
    _, us = run_perftest(
        g.replay, num_iters=PERF_ITERS, num_warmup=PERF_WARMUP, use_cuda_event=True
    )
    dist.barrier()
    return _rank_max(us / GRAPH_CALLS)


def _work(shape, wt, c: Case, tokens: int) -> tuple[int, int]:
    """Cluster-wide GEMM FLOPs and algorithmic bytes (input, the active experts' MXFP4
    weights, routing, output) of one layer call."""
    world, H, I, K = S.ctx.world, shape.model_dim, wt.inter, shape.topk
    flops = 6 * tokens * K * H * I * world
    ids = c.ids_all.flatten()
    active = int(torch.unique(ids[(ids >= 0) & (ids < shape.experts)]).numel())
    per_rank = (
        c.x.numel() * 2
        + active * (2 * I * (H // 2 + H // 32) + H * (I // 2 + I // 32))
        + c.ids.numel() * 8
        + c.ref.numel() * 2
    )
    return flops, per_rank * world


@benchmark()
def test_mega_moe_tp(model: str, mode: str, tokens: int, route: str, seed: int):
    """MegaMoE TP vs the torch reference (not timed): rel_l2 gate, checkAllclose err,
    CUDA-graph latency and roofline numbers per candidate."""
    ctx, shape, wt = S.ctx, MODELS[model], S.weights[model]
    if tokens // ctx.world > max_local(mode, shape, wt):
        raise CaseSkip(
            f"{mode}: up to {max_local(mode, shape, wt)} local tokens (no big-M path)"
        )
    c = make_case(shape, wt, ctx, mode, tokens, route, SEED + 1000 * seed + tokens)
    # name -> (comm_dtype, ar_gather)
    candidates = {
        "megamoe_tp": ("fp8", "bf16"),
        "megamoe_tp bf16comm": ("bf16", "bf16"),
    }
    if mode == "ar":  # the MXFP8 all-gather second hop exists only for ar
        candidates["megamoe_tp ag8"] = ("fp8", "fp8")
        # (bf16 partials + the MXFP8 second hop: the finals polled on the partials' flags)
        candidates["megamoe_tp bf16comm ag8"] = ("bf16", "fp8")
    flops, nbytes = _work(shape, wt, c, tokens)
    ret = {"gfx": get_gfx_runtime()}
    for name, (comm, agather) in candidates.items():
        layer = _layer(model, mode, comm, agather)
        out = torch.empty_like(c.ref, dtype=dtypes.bf16)
        y = call(layer, c, out=out).clone()
        e = rel_l2(y, c.ref)
        ref = c.ref.to(dtypes.fp32)
        err = _rank_max(
            checkAllclose(
                ref,
                y.to(dtypes.fp32),
                rtol=0.1,
                atol=0.1 * float(ref.pow(2).mean().sqrt()),
                msg=f"{name}: ",
                printLog=ctx.rank == 0,
            )
        )
        if not e <= RTOL:
            raise CaseFailure(f"{name}: rel_l2={e:.4f} > {RTOL}")
        if mode == "ar" and not identical_across_ranks(y):
            raise CaseFailure(f"{name}: all-reduce output differs across ranks")
        us = _graph_us(layer, c, out)
        cfg = layer.launch_config(tokens // ctx.world)
        ret[f"{name} cfg"] = (
            f"mt{cfg.mt}{' lb' if cfg.lb else ''}{' ll' if cfg.ll else ''}"
            if cfg is not None
            else "big-M " + ",".join(map(str, layer.bigm_plan(tokens // ctx.world)[0]))
        )
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
        ret[f"{name} rel_l2"] = e
    return ret


CASES = {
    "varying m": case_varying_m,
    "new / freed layers": case_layers,
    "out=": case_out,
    "big-M": case_bigm,
    "big-M bf16 comm": lambda *a: case_bigm(*a, comm="bf16"),
    "big-M int8 comm": lambda *a: case_bigm(*a, comm="int8"),
    "MXFP8 shared expert": case_shared,
    "a16w4 / auto": case_a16,
    "bf16 comm few tokens": case_bf16comm,
    "cuda graph": case_graph,
    "dynamic": lambda *a: case_dynamic(*a, lb=False),
    "dynamic LB": lambda *a: case_dynamic(*a, lb=True),
    "masked ids": case_masked,
    "m=0": case_empty,
}
# model-level cases (fused tail, small-M after LB / prepare: ag_rs only; the others build
# their own layers)
MODEL_CASES = {
    "fused tail": case_tail,
    "small-M after LB": case_smallm_after_lb,
    "prepare, then small-M": case_prepare_smallm,
    "host validation": case_validation,
    "small chain": case_small,
    "cross-rank checks": case_checked,
    "late rank": case_late_rank,
}
AG_RS_CASES = ("fused tail", "small-M after LB", "prepare, then small-M")


@benchmark()
def test_mega_moe_tp_case(model: str, mode: str, case: str):
    """One feature case (varying m, graph replay on new inputs, LB, masked ids, ...)."""
    shape, wt = MODELS[model], S.weights[model]
    if case in CASES:
        out = CASES[case](shape, wt, S.ctx, S, mode)
    else:
        out = MODEL_CASES[case](shape, wt, S.ctx, S)
    return {
        "gfx": get_gfx_runtime(),
        "rel_l2": out if isinstance(out, float) else None,
        "note": out if isinstance(out, str) else "",
    }


def _sp_rs_norm_op(hidden):
    key = ("sp_rs_norm", hidden)
    if key not in S.layers:
        S.layers[key] = SpRsNorm(
            hidden, S.max_tokens, SPRS_EPS, device=S.ctx.device, router=SPRS_ROUTER
        )
    return S.layers[key]


@benchmark()
def test_sp_rs_norm(hidden: int, tokens: int, router: bool):
    """SpRsNorm (+ the fused router) vs torch (not timed), twice back to back on new
    inputs, then timed on the second."""
    ctx = S.ctx
    op = _sp_rs_norm_op(hidden)
    if router and not op.routes(tokens):
        raise CaseFailure(f"router does not run at {tokens} tokens")
    for seed in (1000, 2000):
        inputs = sp_rs_norm_inputs(hidden, tokens, router, seed)
        out, res_out = op(*inputs[:3], router=inputs[3])
        torch.cuda.synchronize()
        e, ref = check_sp_rs_norm(op, inputs, out, res_out)
    m = tokens // ctx.world
    rows = slice(ctx.rank * m, (ctx.rank + 1) * m)
    err = _rank_max(
        checkAllclose(
            ref,
            out[rows].to(dtypes.fp32),
            rtol=1e-2,
            atol=1e-2,
            msg="sp_rs_norm: ",
            printLog=ctx.rank == 0,
        )
    )
    dist.barrier()
    _, us = run_perftest(
        op,
        *inputs[:3],
        router=inputs[3],
        num_iters=PERF_ITERS,
        num_warmup=PERF_WARMUP,
        use_cuda_event=True,
    )
    dist.barrier()
    us = _rank_max(us)
    E = SPRS_ROUTER[0]
    # cluster-wide: the router GEMM; bytes per rank: partials in, own rows of the
    # residual in, res_out + out (+ the gate weight) out
    flops = 2 * tokens * E * hidden if router else 0
    nbytes = ctx.world * 2 * hidden * (tokens + 3 * m + (E if router else 0))
    return {
        "gfx": get_gfx_runtime(),
        "sp_rs_norm us": us,
        "sp_rs_norm TFLOPS": flops / us / 1e6,
        "sp_rs_norm TB/s": nbytes / us / 1e6,
        "sp_rs_norm err": err,
        "sp_rs_norm rel_l2": e,
    }


def _run(fn, *args) -> dict:
    """fn (a @benchmark test); a failure on any rank is recorded in the row's status."""
    ok, msg, row, skip = True, "", None, ""
    try:
        row = fn(*args)
    except CaseSkip as exc:
        skip = str(exc)
    except CaseFailure as exc:
        ok, msg = False, str(exc)
    except Exception as exc:  # noqa: BLE001
        ok, msg = False, f"{type(exc).__name__}: {exc}"
        if S.ctx.rank == 0:
            traceback.print_exc()
    ok = S.ctx.all_ok(ok)
    row = row if row is not None else {"case": fn.__name__, "args": args}
    row["status"] = (
        f"SKIP {skip}" if ok and skip else "PASS" if ok else f"FAIL {msg}".strip()
    )
    return row


def summarize(name: str, rows: list) -> None:
    if rows and S.ctx.rank == 0:
        aiter.logger.info(
            "%s summary (markdown):\n%s",
            name,
            pd.DataFrame(rows)
            .pipe(lambda df: df[[c for c in df.columns if c != "status"] + ["status"]])
            .to_markdown(index=False),
        )


def main() -> int:
    global S
    # whole-op arch gate before anything launches (positive allow-list)
    if get_gfx_runtime() not in SUPPORTED_GFX:
        if int(os.environ.get("RANK", "0")) == 0:
            aiter.logger.warning(
                "MegaMoE TP unsupported on %s; skipping", get_gfx_runtime()
            )
        return 0
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter, description=__doc__
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=["m3", "glm5"],
        choices=list(MODELS),
        help="Models.\n    e.g.: --models m3",
    )
    parser.add_argument(
        "--modes",
        nargs="*",
        default=list(MODES),
        choices=list(MODES),
        help="comm_mode.\n    e.g.: --modes ag_rs",
    )
    parser.add_argument(
        "-t",
        "--tokens",
        type=int,
        nargs="*",
        default=[8, 64, 256],
        help="GLOBAL tokens per forward (multiples of tp).\n    e.g.: -t 256 2048",
    )
    parser.add_argument(
        "-r",
        "--routes",
        nargs="*",
        default=["balanced", "random", "hot"],
        choices=["balanced", "random", "hot", "subset", "shared"],
        help="Routing distributions.\n    e.g.: -r random",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="*",
        default=[0, 1],
        help="Input / routing seeds.\n    e.g.: --seeds 0",
    )
    parser.add_argument(
        "--cases",
        nargs="*",
        default=[*CASES, *MODEL_CASES],
        choices=[*CASES, *MODEL_CASES],
        help="Feature cases.\n    e.g.: --cases 'cuda graph' 'fused tail'",
    )
    args = parser.parse_args()

    ctx = Ctx()
    if ctx.rank != 0:
        aiter.logger.setLevel("WARNING")
    bad = [t for t in args.tokens if t <= 0 or t % ctx.world]
    if bad:
        raise ValueError(f"tokens {bad} must be positive multiples of tp={ctx.world}")
    max_tokens = max(args.tokens)
    S = Session(ctx, max(max_tokens // ctx.world, 128), max_tokens, {}, {})

    rows = {"accuracy + perf": [], "feature cases": [], "SpRsNorm": []}
    for model in args.models:
        S.weights = {model: build_weights(MODELS[model], ctx, SEED)}
        for mode, tokens, route, seed in itertools.product(
            args.modes, args.tokens, args.routes, args.seeds
        ):
            rows["accuracy + perf"].append(
                _run(test_mega_moe_tp, model, mode, tokens, route, seed)
            )
        for mode, case in itertools.product(args.modes, CASES):
            if case in args.cases:
                rows["feature cases"].append(
                    _run(test_mega_moe_tp_case, model, mode, case)
                )
        for case in MODEL_CASES:
            if case in args.cases and (
                case not in AG_RS_CASES or "ag_rs" in args.modes
            ):
                rows["feature cases"].append(
                    _run(test_mega_moe_tp_case, model, "ag_rs", case)
                )
        S.layers, S.weights = {}, {}
        gc.collect()
        torch.cuda.empty_cache()
        dist.barrier()
    routed = max_tokens // (16 * ctx.world) * 16 * ctx.world
    for tokens, router in ((routed, True), (max_tokens, False)):
        if tokens:
            rows["SpRsNorm"].append(_run(test_sp_rs_norm, SPRS_HIDDEN, tokens, router))
    S.layers = {}

    for name, r in rows.items():
        summarize(f"MegaMoE TP tp{ctx.world} {name}", r)
    failed = [
        r
        for rs in rows.values()
        for r in rs
        if not r["status"].startswith(("PASS", "SKIP"))
    ]
    total = sum(len(rs) for rs in rows.values())
    if ctx.rank == 0:
        aiter.logger.info("MegaMoE TP: %d/%d passed", total - len(failed), total)
        for r in failed:
            aiter.logger.error(
                "FAIL %s", {k: v for k, v in r.items() if " " not in k and k != "gfx"}
            )
    dist.barrier()
    dist.destroy_process_group()
    return 1 if failed else 0


def _relaunch() -> int:
    """Plain ``python3`` run (CI): torchrun on up to 8 GPUs, or skip."""
    from aiter.ops.flydsl.mega_moe_tp import mega_moe_tp_supported

    n = torch.cuda.device_count()
    if n < 2 or not mega_moe_tp_supported():
        print("test_mega_moe_tp: skipped (needs >= 2 gfx950 GPUs)", flush=True)
        return 0
    n = 8 if n >= 8 else 4 if n >= 4 else 2
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone"]
    cmd += [f"--nproc_per_node={n}", os.path.abspath(__file__), *sys.argv[1:]]
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main() if "RANK" in os.environ else _relaunch())
