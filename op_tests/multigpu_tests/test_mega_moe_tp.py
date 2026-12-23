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
import traceback
from dataclasses import dataclass

import pandas as pd
import torch
import torch.distributed as dist

import aiter
from aiter import dtypes
from aiter.fused_moe import torch_moe_stage1, torch_moe_stage2
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.kernels.mega_moe_tp.bigm_compute import bigm_fits
from aiter.ops.flydsl.kernels.mega_moe_tp.mega_moe_tp_config import DYN_MAX, PAD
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
# tight FP32-oracle rel_l2 gate for A8W4 (act_dtype="fp8" vs unquantized a16=True oracle)
A8W4_RTOL = 0.08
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
    "dsv41": ModelShape("dsv41", 5120, 2560, 385, 7, aiter.ActivationType.Silu),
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
def torch_partial(shape, wt: Weights, x, w, ids, a16=False, act=None, h4=False):
    """a16: bf16 activations (a16w4) instead of MXFP4 ones; h4: MXFP8 a1 + MXFP4
    intermediate (h_dtype="fp4" with act_dtype="fp8"); act: the activations (x and the
    hidden one) through this quant-dequant instead (the small chain's rounding)"""
    beta = situ(shape) or (1.0, 1.0)
    quant = aiter.get_torch_quant(QUANT_TYPE)
    if act is not None:
        a16, x = True, act(x.float()).to(x.dtype)
    elif a16 and h4:
        x = even_mxfp8(x.float()).to(x.dtype)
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
    a2, a2s = (out1, None) if (a16 and not h4) else quant(out1, quant_dtype=FP4)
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
    h4=False,
) -> Case:
    """a16: the reference on bf16 activations; shared: the last expert's MXFP8 weights
    (build_shared), its routes' reference on them; edit_ids: applied to this
    rank's routing ids"""
    m = tokens // ctx.world
    if mode == "ag_rs":
        gen = torch.Generator(device=ctx.device).manual_seed(seed + 7919 * ctx.rank)
        x = torch.randn(
            (m, shape.model_dim), dtype=dtypes.bf16, device=ctx.device, generator=gen
        )
        w, ids = route(m, shape, kind, gen, ctx.device)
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
    if edit_ids is not None:
        ids = edit_ids(ids)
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
        full = _ref(shape, wt, *parts, a16, shared, h4=h4)
        dist.all_reduce(full)
        ref = full[ctx.rank * m : (ctx.rank + 1) * m]
        ids_all = parts[2]
    else:
        ref = _ref(shape, wt, x, w_ref, ids_ref, a16, shared, h4=h4)
        dist.all_reduce(ref)
        ids_all = ids_ref
    return Case(x.contiguous(), w, ids, ref, ids_all)


def _ref(shape, wt, x, w, ids, a16=False, shared=None, h4=False):
    if shared is None:
        return torch_partial(shape, wt, x, w, ids, a16, h4=h4)
    # the routed experts' routes on the MXFP4 weights + the shared expert's on its MXFP8 ones
    sh = ids == shape.experts - 1
    y = torch_partial(
        shape, wt, x, torch.where(sh, 0.0, w), torch.where(sh, 0, ids), a16, h4=h4
    )
    w_sh = torch.where(sh, w, 0.0).sum(1, keepdim=True)
    return y + torch_partial(
        shape, shared, x, w_sh, torch.zeros_like(ids[:, :1]), a16, h4=h4
    )


class CaseFailure(AssertionError):
    pass


class CaseSkip(Exception):
    pass


_CAP: dict = {}


def max_local(mode: str, shape, wt, act_dtype: str = "fp4") -> int:
    """the test layers' max_local_tokens: the session's, else (no big-M path for the
    shape / mode / act_dtype) the largest the small-batch engine alone takes (the layer's
    own limit, fit_max_local; once per model, mode, and act_dtype)"""
    key = (shape.name, mode, act_dtype)
    if key not in _CAP:
        layer = new_layer(
            shape,
            wt,
            S.ctx,
            mode,
            S.max_local,
            fit_max_local=True,
            act_dtype=act_dtype,
        )
        cap = layer.max_local_tokens
        if act_dtype == "fp8" and not layer.bigm_m:
            cap = min(cap, DYN_MAX // S.ctx.world)
        _CAP[key] = cap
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
    layer.clear_errors()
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


def case_bigm(shape, wt, ctx, S, mode, comm="fp8", p_dtype="fp8"):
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
        p_dtype=p_dtype,
    )
    if not layer.bigm_m:
        return "skipped (no big-M path)"
    worst = 0.0
    if p_dtype == "bf16":
        layer.prepare([pad])
        worst = _bigm_graph_replay(
            layer, shape, wt, ctx, mode, pad * ctx.world, replays=3
        )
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
    layer.close()
    layer.close()
    return worst


def _check_bigm(y, c: Case, rtol=RTOL, what="fused vs torch", miss_lim=None):
    e, miss = rel_l2(y, c.ref), _rank_miss(y, c)
    if miss_lim is None:
        miss_lim = 0.025 if rtol == A8W4_RTOL else CLOSE_MISS
    rn = c.ref.float().norm(dim=1)
    dn = (y.float() - c.ref.float()).norm(dim=1)
    row_e = _rank_max(float(torch.where(rn > 1e-6, dn / rn.clamp_min(1e-6), dn).max()))
    row_lim = max(2 * rtol, 0.16)
    if not (e <= rtol and miss <= miss_lim and row_e <= row_lim):
        raise CaseFailure(
            f"{what}: rel_l2={e:.4f} (<= {rtol}), miss={miss:.4f} (<= {miss_lim}), "
            f"worst_row={row_e:.4f} (<= {row_lim})"
        )
    return e


def _check_tail_oracle(ctx, layer, y_own, res_in, nw, outs, tn_local, bf16):
    r_ref, xn_r, s_ref_r = ref_tail(y_own, res_in, nw, layer.engine.tn_eps)
    if tn_local:
        xn, s_ref = xn_r, s_ref_r
    else:
        gather = []
        for t_ in (xn_r, s_ref_r):
            g = [torch.empty_like(t_) for _ in range(ctx.world)]
            dist.all_gather(g, t_)
            gather.append(torch.cat(g))
        xn, s_ref = gather
    fp8 = torch.float8_e4m3fn
    q_ref = (xn.to(dtypes.bf16).float() / s_ref[:, None]).clamp(-448, 448).to(fp8)
    e_ref = float((q_ref.float() * s_ref[:, None] - xn).norm() / xn.norm())
    res_out, q, s = outs[1], outs[2], outs[3]
    e_q = float((q.view(fp8).float() * s[:, None] - xn).norm() / xn.norm())
    bad = [
        what
        for what, ok in (
            (
                "res_out vs ref",
                torch.allclose(res_out.float(), r_ref.float(), rtol=1e-2, atol=1e-2),
            ),
            (f"q rel {e_q:.4f} (fp8 {e_ref:.4f})", e_q < 1.05 * e_ref),
            ("scale vs ref", float(((s - s_ref).abs() / s_ref).max()) < 1e-2),
            ("bf16 rows vs ref", not bf16 or rel_l2(outs[4], xn) < 0.01),
        )
        if not ok
    ]
    if not ctx.all_ok(not bad):
        raise CaseFailure(
            f"tail oracle tn_local={tn_local} bf16={bf16}: {bad or 'other rank'}"
        )


def case_bigm_frontend_guards(shape, wt, ctx, _S, mode):
    """Queue differently sized calls with duplicate, masked and aliased inputs."""
    if ctx.world not in (2, 4, 8) or not bigm_fits(shape.model_dim, wt.inter, a8=True):
        return "skipped (needs a supported A8W4 BigM shape and TP2/4/8)"

    def duplicates(ids):
        ids[:, 1] = ids[:, 0]
        return ids

    use_tail = mode == "ag_rs"
    rows = (PAD, 1536 // ctx.world, 2048 // ctx.world)
    cases = [
        make_case(
            shape,
            wt,
            ctx,
            mode,
            m * ctx.world,
            "random",
            SEED + m,
            a16=True,
            edit_ids=(
                (lambda ids: ids.fill_(-1))
                if i == 1 and use_tail and ctx.rank == 0
                else duplicates
            ),
        )
        for i, m in enumerate(rows)
    ]
    first = cases[0]
    storage = torch.empty(first.x.numel() + 1, device=ctx.device, dtype=first.x.dtype)
    first.x = storage[1:].view_as(first.x).copy_(first.x)
    assert first.x.data_ptr() % 16 != 0
    outputs = [torch.empty_like(c.x) for c in cases]
    if use_tail:
        # Shift the output by a row to overlap the residual across CTA boundaries.
        backing = first.x.new_empty((rows[-1] + 1, shape.model_dim))
        res_in, outputs[-1] = backing[:-1], backing[1:]
        saved_res = cases[-1].x.clone()
        res_out = torch.empty_like(saved_res)
        gain = first.x.new_full((shape.model_dim,), 0.25)

    layer = new_layer(
        shape,
        wt,
        ctx,
        mode,
        rows[-1],
        act_dtype="fp8",
        bigm_min_tokens=PAD * ctx.world,
    )
    try:
        if not layer.bigm_m:
            raise CaseFailure("frontend regression must exercise BigM")
        layer.prepare(rows, tail=use_tail)

        def step(residual=None):
            # Keep work queued and vary arrivals at the following peer exchanges.
            if ctx.rank == 1:
                torch.cuda._sleep(1_000_000)
            layer(first.x, first.w, first.ids, out=outputs[0])
            if ctx.rank == 1:
                torch.cuda._sleep(1_000_000)
            middle, last = cases[1:]
            layer(middle.x, middle.w, middle.ids, out=outputs[1])
            tail = (residual, res_out, gain) if use_tail else None
            return layer(last.x, last.w, last.ids, out=outputs[-1], tail=tail)

        def reset_outputs(residual=None):
            for out in outputs:
                out.fill_(float("nan"))
            if residual is not None:
                residual.copy_(saved_res)
                res_out.fill_(float("nan"))

        def check_outputs(result, label):
            torch.cuda.synchronize()
            if not ctx.all_ok(not layer.poll_errors()):
                raise CaseFailure(f"{label}: watchdog error {layer.poll_errors()}")
            err = max(
                _check_bigm(out, c, A8W4_RTOL, f"{label}, local rows={m}")
                for m, c, out in zip(rows, cases, outputs)
            )
            if use_tail:
                own = slice(ctx.rank * rows[-1], (ctx.rank + 1) * rows[-1])
                _check_tail_oracle(
                    ctx,
                    layer,
                    outputs[-1],
                    saved_res,
                    gain,
                    (outputs[-1], res_out, result[1][own], result[2][own]),
                    tn_local=True,
                    bf16=False,
                )
            return err

        shifted = res_in if use_tail else None
        reset_outputs(shifted)
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = step(shifted)
        graph_error = 0.0
        for _ in range(3):
            reset_outputs(shifted)
            graph.replay()
            graph_error = max(graph_error, check_outputs(result, "queued graph"))
        exact = outputs[-1] if use_tail else None
        reset_outputs(exact)
        dist.barrier()
        return max(graph_error, check_outputs(step(exact), "queued eager"))
    finally:
        layer.close()


def _bigm_graph_replay(
    layer,
    shape,
    wt,
    ctx,
    mode,
    tokens,
    tail=False,
    bf16=False,
    tn_local=True,
    a16_ref=False,
    h4=False,
    rtol=RTOL,
    miss_lim=None,
    replays=6,
):
    """Capture BigM immediately after prepare() and verify mutated replays vs eager."""
    cases = [
        make_case(
            shape,
            wt,
            ctx,
            mode,
            tokens,
            "random",
            SEED + tokens + s,
            a16=a16_ref,
            h4=h4,
        )
        for s in (3, 4, 5)
    ]
    H = shape.model_dim
    m = cases[0].x.shape[0] if mode == "ag_rs" else -(-tokens // ctx.world)
    rows_sl = slice(ctx.rank * m, (ctx.rank + 1) * m) if tn_local else slice(None)
    if tail:
        layer.engine.tn_local = tn_local
    res_cases, nw_cases = [], []
    if tail:
        for s, c in enumerate(cases):
            gen_r = torch.Generator(device=ctx.device).manual_seed(77 + ctx.rank + s)
            gen_w = torch.Generator(device=ctx.device).manual_seed(99 + s)
            res_cases.append(
                torch.randn(c.x.shape, generator=gen_r, device=ctx.device).to(
                    dtypes.bf16
                )
            )
            nw = 0.1 * torch.randn((H,), generator=gen_w, device=ctx.device).to(
                dtypes.bf16
            )
            dist.broadcast(nw, src=0)
            nw_cases.append(nw)

    def _run_step(x, w, ids, out, res=None, nw=None):
        if tail:
            outs = layer(x, w, ids, out=out, tail=(res, res, nw), bf16=bf16)
            return (outs[0], res, *(t[rows_sl] for t in outs[1:]))
        return (layer(x, w, ids, out=out),)

    cx, cw, cids = cases[0].x.clone(), cases[0].w.clone(), cases[0].ids.clone()
    gout = torch.empty_like(cases[0].ref, dtype=dtypes.bf16)
    cres = res_cases[0].clone() if tail else None
    cnw = nw_cases[0].clone() if tail else None
    dist.barrier()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        gtup = _run_step(cx, cw, cids, gout, cres, cnw)

    worst, replayed = 0.0, []
    for i in range(replays):
        k = i % len(cases)
        cx.copy_(cases[k].x)
        cw.copy_(cases[k].w)
        cids.copy_(cases[k].ids)
        gout.fill_(float("nan"))
        if tail:
            cres.copy_(res_cases[k])
            cnw.copy_(nw_cases[k])
        g.replay()
        torch.cuda.synchronize()
        ok = (
            not layer.poll_errors()
            and bool(torch.isfinite(gtup[0]).all())
            and gtup[0].data_ptr() == gout.data_ptr()
        )
        if not ctx.all_ok(ok):
            raise CaseFailure(
                f"M={tokens} replay={i}: err={layer.poll_errors()} invalid graph output"
            )
        worst = max(
            worst,
            _check_bigm(
                gtup[0], cases[k], rtol, f"M={tokens} replay={i}", miss_lim=miss_lim
            ),
        )
        replayed.append(tuple(t.clone() for t in gtup))

    eager = []
    for s, c in enumerate(cases):
        out_e = torch.full_like(c.ref, float("nan"), dtype=dtypes.bf16)
        res_e = res_cases[s].clone() if tail else None
        nw_e = nw_cases[s] if tail else None
        et = tuple(t.clone() for t in _run_step(c.x, c.w, c.ids, out_e, res_e, nw_e))
        torch.cuda.synchronize()
        if not ctx.all_ok(not layer.poll_errors()):
            raise CaseFailure(f"watchdog error after replay: {layer.poll_errors()}")
        if tail and s == 0:
            _check_tail_oracle(
                ctx, layer, et[0], res_cases[0], nw_e, et, tn_local, bf16
            )
        eager.append(et)

    for i, rep in enumerate(replayed):
        k = i % len(cases)
        if not ctx.all_ok(all(torch.equal(a, b) for a, b in zip(rep, eager[k]))):
            raise CaseFailure(f"M={tokens} replay={i}: graph != eager")
    if tail:
        layer.engine.tn_local = True
    return worst


def case_bigm_graph(shape, wt, ctx, S, mode):
    """BigM CUDA graph capture + mutated replays (ag_rs plain & tail bf16, ar even & uneven)."""
    pad = 64
    cap = max_local(mode, shape, wt)
    if cap < pad:
        return "skipped (max_local_tokens < 64)"
    layer = new_layer(shape, wt, ctx, mode, cap, "fp8", bigm_min_tokens=pad * ctx.world)
    try:
        if not layer.bigm_m:
            return "skipped (no big-M path)"
        cold_c = make_case(shape, wt, ctx, mode, pad * ctx.world, "random", SEED)

        def _cold_capture():
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                layer(cold_c.x, cold_c.w, cold_c.ids)

        expect_raise(
            _cold_capture,
            "unprepared big-M inside CUDA graph capture",
            errors=(RuntimeError,),
        )
        prep_counts = sorted({pad, min(pad + 1, cap)})
        layer.prepare(prep_counts, tail=False, tail_bf16=False)
        tokens = (
            [c * ctx.world for c in prep_counts]
            if mode == "ag_rs"
            else [pad * ctx.world, *([pad * ctx.world + 1] if cap > pad else [])]
        )
        worst = 0.0
        for t in tokens:
            worst = max(
                worst, _bigm_graph_replay(layer, shape, wt, ctx, mode, t, replays=6)
            )
        if mode == "ag_rs":
            for tn_local, bf16 in ((True, False), (False, True)):
                layer.engine.tn_local = tn_local
                layer.prepare([pad], tail=True, tail_bf16=True)
                worst = max(
                    worst,
                    _bigm_graph_replay(
                        layer,
                        shape,
                        wt,
                        ctx,
                        mode,
                        pad * ctx.world,
                        tail=True,
                        bf16=bf16,
                        tn_local=tn_local,
                        replays=6,
                    ),
                )
        # Verify reset() restarts device-resident epochs and SDMA bases cleanly.
        layer.reset()
        worst = max(
            worst,
            _bigm_graph_replay(layer, shape, wt, ctx, mode, pad * ctx.world, replays=3),
        )
    finally:
        layer.close()

    if mode == "ar":
        # Cover ar_gather="auto" (YG8 direct-out path) under mutated CUDAGraph replay.
        layer_yg8 = new_layer(
            shape,
            wt,
            ctx,
            mode,
            cap,
            "fp8",
            ar_gather="auto",
            bigm_min_tokens=pad * ctx.world,
        )
        try:
            if layer_yg8.bigm_m:
                layer_yg8.prepare([pad], tail=False, tail_bf16=False)
                if not layer_yg8.bigm().yg8:
                    raise CaseFailure("ar_gather='auto' did not enable big-M YG8")
                worst = max(
                    worst,
                    _bigm_graph_replay(
                        layer_yg8, shape, wt, ctx, mode, pad * ctx.world, replays=4
                    ),
                )
                # Regression: out=x (aliasing replicated input) under AR CUDA graph capture
                # immediately after prepare() must not cold-allocate or corrupt x.
                c_al = make_case(
                    shape, wt, ctx, mode, pad * ctx.world, "random", SEED + 41
                )
                ax = c_al.x.clone()
                g_al = torch.cuda.CUDAGraph()
                dist.barrier()
                with torch.cuda.graph(g_al):
                    ay = layer_yg8(ax, c_al.w, c_al.ids, out=ax)
                ax.copy_(c_al.x)
                g_al.replay()
                torch.cuda.synchronize()
                if not ctx.all_ok(
                    not layer_yg8.poll_errors() and ay.data_ptr() == ax.data_ptr()
                ):
                    raise CaseFailure("ar out=x graph capture failed")
                worst = max(worst, _check_bigm(ay, c_al, RTOL, "ar out=x graph"))
        finally:
            layer_yg8.close()
    return worst


def case_bigm_a8w4(shape, wt, ctx, S, mode):
    """BigM act_dtype='fp8' (A8W4): FP32-oracle accuracy, CUDAGraph, tail, and MXFP8 shared."""
    big_ok = (
        shape.model_dim % 256 == 0
        and 0 < shape.experts - 1 < 1024
        and shape.topk <= 64
        and wt.inter % 128 == 0
        and bigm_fits(shape.model_dim, wt.inter, True)
    )
    pad = 64
    cap = max_local(mode, shape, wt, act_dtype="fp8")
    max_loc = max(cap, DYN_MAX // ctx.world + pad) if big_ok else cap
    layer = new_layer(shape, wt, ctx, mode, max_loc, "fp8", act_dtype="fp8")
    try:
        if not layer.bigm_m:
            if big_ok:
                raise CaseFailure(
                    f"{shape.name} ({mode}): expected bigm_m > 0 for act_dtype='fp8', got 0"
                )
            return "skipped (no big-M path)"
        m_lo = layer.bigm_m
        ag_rs = mode == "ag_rs"
        if ag_rs:
            layer.engine.tn_local = False
        layer.prepare([m_lo], tail=ag_rs, tail_bf16=ag_rs)
        worst = _bigm_graph_replay(
            layer,
            shape,
            wt,
            ctx,
            mode,
            m_lo * ctx.world,
            tail=ag_rs,
            bf16=ag_rs,
            tn_local=False,
            a16_ref=True,
            rtol=A8W4_RTOL,
            replays=6,
        )
        extra = [t for t in ((m_lo + 1) * ctx.world,) if m_lo + 1 <= max_loc]
        if not ag_rs:
            extra.append(m_lo * ctx.world + 1)
        for t in extra:
            c = make_case(shape, wt, ctx, mode, t, "random", SEED + t, a16=True)
            out = torch.full_like(c.ref, float("nan"), dtype=dtypes.bf16)
            y = call(layer, c, out=out)
            worst = max(worst, _check_bigm(y, c, A8W4_RTOL, f"a8w4 M={t}"))
            if not ag_rs and not identical_across_ranks(y):
                raise CaseFailure(f"a8w4 ar M={t}: output differs across ranks")
        # Exercise repeated calls on BigM to verify zero stale-ctrl/stale-LDS NaNs.
        c_rep = make_case(
            shape, wt, ctx, mode, m_lo * ctx.world, "random", SEED + 55, a16=True
        )
        for rep in range(3):
            y_rep = call(layer, c_rep)
            worst = max(
                worst,
                _check_bigm(
                    y_rep, c_rep, A8W4_RTOL, f"a8w4 M={m_lo * ctx.world} rep={rep}"
                ),
            )
    finally:
        layer.close()

    # Opt-in group-16 INT4 wire (comm_dtype="int4") on BigM when D % 512 == 0.
    if shape.model_dim % 512 == 0:
        layer_i4 = new_layer(
            shape,
            wt,
            ctx,
            mode,
            max_loc,
            comm_dtype="int4",
            ar_gather="auto",
            act_dtype="fp8",
            h_dtype="fp4",
        )
        try:
            layer_i4.prepare([m_lo], tail=False, tail_bf16=False)
            int4_rtol = 0.10 if ag_rs else 0.13
            int4_miss_lim = 0.10 if ag_rs else 0.20
            worst = max(
                worst,
                _bigm_graph_replay(
                    layer_i4,
                    shape,
                    wt,
                    ctx,
                    mode,
                    m_lo * ctx.world,
                    a16_ref=True,
                    h4=True,
                    rtol=int4_rtol,
                    miss_lim=int4_miss_lim,
                    replays=4,
                ),
            )
            c_i4 = make_case(
                shape,
                wt,
                ctx,
                mode,
                m_lo * ctx.world,
                "random",
                SEED + 61,
                a16=True,
                h4=True,
            )
            y_i4 = call(layer_i4, c_i4)
            worst = max(
                worst,
                _check_bigm(y_i4, c_i4, int4_rtol, "a8w4 int4 eager", int4_miss_lim),
            )
            if not ag_rs and not identical_across_ranks(y_i4):
                raise CaseFailure("a8w4 int4 ar: output differs across ranks")
        finally:
            layer_i4.close()

    # Opt-in MXFP4 intermediate H (h_dtype="fp4") with A8W4: verify mutated CUDAGraph
    # replay (NaN-filled out=), bit-exact eager parity, and accuracy against an independent
    # a1=bf16, a2=MXFP4 torch oracle.
    layer_h4 = new_layer(
        shape, wt, ctx, mode, max_loc, "fp8", act_dtype="fp8", h_dtype="fp4"
    )
    try:
        layer_h4.prepare([m_lo], tail=False, tail_bf16=False)
        worst = max(
            worst,
            _bigm_graph_replay(
                layer_h4,
                shape,
                wt,
                ctx,
                mode,
                m_lo * ctx.world,
                a16_ref=True,
                h4=True,
                rtol=RTOL,
                replays=4,
            ),
        )
    finally:
        layer_h4.close()

    # MXFP8 shared expert + A8W4 routed experts on BigM.
    sh = build_shared(shape, wt, ctx, SEED)
    layer_sh = new_layer(
        shape, wt, ctx, mode, max_loc, "fp8", act_dtype="fp8", shared=sh
    )
    try:
        c_sh = make_case(
            shape,
            wt,
            ctx,
            mode,
            m_lo * ctx.world,
            "shared",
            SEED + 99,
            a16=True,
            shared=sh,
        )
        y_sh = call(layer_sh, c_sh)
        worst = max(
            worst, _check_bigm(y_sh, c_sh, A8W4_RTOL, f"a8w4 sh8 M={m_lo * ctx.world}")
        )
    finally:
        layer_sh.close()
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


def check_sp_rs_norm(op, inputs, out, res_out):
    """rel_l2 of (res_out, out) vs torch (+ the router's experts / weights); raises on a
    mismatch. Returns (rel_l2, torch normed rows of this rank)."""
    ctx = S.ctx
    part, res, w, rt = inputs
    E, K, scale, shared_w = SPRS_ROUTER
    m = part.shape[0] // ctx.world
    tot = part.float()
    dist.all_reduce(tot)
    rows = slice(ctx.rank * m, (ctx.rank + 1) * m)
    h = tot[rows] + res[rows].float()
    ref = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + SPRS_EPS) * (w.float() + 1)
    e = max(rel_l2(res_out[rows], h), rel_l2(out[rows], ref))
    bad, info = op.poll_errors() or not e < 0.01, f"rel_l2={e:.4f}"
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
        bad = bad or float(st[0] / st[1]) < 0.9 or e_w > 0.02
        bad = bad or not bool((ids[:, K] == E).all() and (tw[:, K] == shared_w).all())
    if not ctx.all_ok(not bad):
        raise CaseFailure(f"M={part.shape[0]} router={rt is not None}: {info}")
    return e, ref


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
    layer = new_layer(shape, wt, ctx, "ag_rs", max_local("ag_rs", shape, wt))
    c = make_case(shape, wt, ctx, "ag_rs", 8 * ctx.world, "random", 5)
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


def _layer(
    model: str, mode: str, comm_dtype: str, ar_gather: str, act_dtype: str = "fp4"
):
    key = (model, mode, comm_dtype, ar_gather, act_dtype)
    if key not in S.layers:
        S.layers[key] = new_layer(
            MODELS[model],
            S.weights[model],
            S.ctx,
            mode,
            max_local(mode, MODELS[model], S.weights[model], act_dtype),
            comm_dtype,
            ar_gather,
            act_dtype=act_dtype,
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
def test_mega_moe_tp(
    model: str, mode: str, tokens: int, route: str, seed: int, act_dtype: str = "fp4"
):
    """MegaMoE TP vs the torch reference (not timed): rel_l2 gate, checkAllclose err,
    CUDA-graph latency and roofline numbers per candidate."""
    ctx, shape, wt = S.ctx, MODELS[model], S.weights[model]
    cap = max_local(mode, shape, wt, act_dtype)
    if tokens // ctx.world > cap:
        raise CaseSkip(f"{mode} {act_dtype}: up to {cap} local tokens")
    c = make_case(
        shape,
        wt,
        ctx,
        mode,
        tokens,
        route,
        SEED + 1000 * seed + tokens,
        a16=(act_dtype == "fp8"),
    )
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
    gate = A8W4_RTOL if act_dtype == "fp8" else RTOL
    miss_lim = 0.025 if act_dtype == "fp8" else CLOSE_MISS
    row_lim = max(2 * gate, 0.16)
    for name, (comm, agather) in candidates.items():
        layer = _layer(model, mode, comm, agather, act_dtype)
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
        rn = ref.norm(dim=1)
        dn = (y.to(dtypes.fp32) - ref).norm(dim=1)
        row_e = _rank_max(
            float(torch.where(rn > 1e-6, dn / rn.clamp_min(1e-6), dn).max())
        )
        if not (e <= gate and err <= miss_lim and row_e <= row_lim):
            raise CaseFailure(
                f"{name}: rel_l2={e:.4f} (<= {gate}), miss={err:.4f} (<= {miss_lim}), "
                f"worst_row={row_e:.4f} (<= {row_lim})"
            )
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
    "big-M bf16 routes": lambda *a: case_bigm(*a, comm="bf16", p_dtype="bf16"),
    "big-M graph": case_bigm_graph,
    "big-M a8w4": case_bigm_a8w4,
    "big-M frontend guards": case_bigm_frontend_guards,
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
        "--act-dtype",
        nargs="*",
        default=["fp4"],
        choices=["fp4", "fp8"],
        help="Activation precision.\n    e.g.: --act-dtype fp4 fp8",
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
        for mode, act_dtype, tokens, route, seed in itertools.product(
            args.modes, args.act_dtype, args.tokens, args.routes, args.seeds
        ):
            rows["accuracy + perf"].append(
                _run(test_mega_moe_tp, model, mode, tokens, route, seed, act_dtype)
            )
        for layer in S.layers.values():
            layer.close()
        S.layers = {}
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
            rows["SpRsNorm"].append(_run(test_sp_rs_norm, 6144, tokens, router))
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
