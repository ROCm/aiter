# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""fused_moe(deterministic=True) for MXFP4 MoE (gfx950), FP8 MoE and BF16 MoE (gfx942).

A token's output must be bitwise the same whatever the batch it is in and from
run to run, including across the token counts where the default changes its
kernels, tiles or activation dtype, and it must be as accurate as the
default. For MXFP4 weights, the deterministic path takes gate/up-interleaved
weights and MXFP8 activations, as the default does from 256 tokens. SwiGLU and
SiLU experts are covered.

The bf16 checks (test_bf16_*, gfx942) cover unquantized weights (QuantType.No)
with bf16 activations, one kernel structure for every token count, and the
guards that refuse what the mode does not run. The reference is float64, rounded
to bf16 where the kernels round; each element may differ from it only by the
rounding of one step, and an output must be bitwise the same whatever the batch.

The FP8 checks (test_fp8_*, gfx942) cover both FP8 weight schemes: one scale
per 128x128 block (QuantType.per_128x128, which fused_moe reads as per_1x128)
and one per output channel (QuantType.per_Token, PTPC), at the routed-expert
shape of North Mini Code (hidden 2048, intermediate 768, 128 experts, top-k
8) and widths that change the tiles. There the mode runs one pipeline and
lets the token count choose the height of its row blocks (tiles of 16, 32 or
64 rows), which is batch invariant only if a token has the same bits on every
tile; that is asserted for the tiles of a shape. The reference is float64 on
the CPU, and both the relative L2 error of each token's row and the largest
error of one element are bounded.

Run (the checks of the GPU's architecture; on gfx950 then a latency sweep of
the default and the deterministic path that ends in a markdown table, on
gfx942 the GPU-time sweep only with --bench):
    python3 op_tests/test_moe_mxfp4_deterministic.py
    python3 op_tests/test_moe_mxfp4_deterministic.py -t 1 256 -s 3072,3072,128,4
    python3 op_tests/test_moe_mxfp4_deterministic.py --bench -t 1 64 -q per_Token -l 7
    pytest op_tests/test_moe_mxfp4_deterministic.py -q
"""

import argparse
import contextlib
import dataclasses
import functools
import itertools
import math
import statistics
import sys
import time
import types

import pandas as pd
import pytest
import torch
import torch.nn.functional as F
import torch.profiler as tpf

import aiter
import aiter.fused_moe as fused_moe_module
import aiter.moev2.segments.deterministic as deterministic_module
from aiter import ActivationType, QuantType, dtypes
from aiter.fused_moe import (
    fused_moe,
    fused_moe_prepare_stage2,
    fused_topk,
    torch_moe_stage1,
    torch_moe_stage2,
)
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.moev2 import hooks as moev2_hooks
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.types import Stage2ScatterContext
from aiter.ops.flydsl.moe_common import GateMode
from aiter.ops.moe_limits import SWIGLU_DEFAULT_LIMIT, normalize_swiglu_limit
from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight, shuffle_weight_a16w4
from aiter.test_common import benchmark, checkAllclose, run_perftest

SUPPORTED_GFX = ["gfx950"]

_SKIP = pytest.mark.skipif(
    get_gfx_runtime() not in SUPPORTED_GFX,
    reason="fused_moe(deterministic=True) with MXFP4 weights requires gfx950",
)

# Token counts on both sides of where the default switches the activation dtype
# (256) and where the deterministic tile height grows (2,048), plus 1,024.
_PREFIXES = (1, 31, 255, 256, 257, 1024, 1025, 2048, 2049)
_M = 2304
# checkAllclose against the bf16-activation torch reference. The MXFP8 activations
# (e4m3: 3 mantissa bits) put most elements a few percent off, so compare at 10%
# and allow at most 0.1% of the elements outside (measured on MI350X: <= 0.03%).
_RTOL = _ATOL = 0.1
_ERR_MAX = 1e-3


def _cos_diff(x, y):
    x, y = x.double(), y.double()
    denom = (x * x + y * y).sum()
    return float(1 - 2 * (x * y).sum() / denom)


def _err(ref, out, msg):
    """checkAllclose mismatch ratio against the torch reference, in fp32."""
    return checkAllclose(
        ref.to(dtypes.fp32),
        out.to(dtypes.fp32),
        rtol=_RTOL,
        atol=_ATOL,
        tol_err_ratio=_ERR_MAX,
        msg=f"{msg}: ",
    )


def _problem(M, model_dim, inter_dim, E, topk, bias=True, interleaved=True):
    dtype = dtypes.bf16
    torch.manual_seed(0)
    torch.cuda.manual_seed(0)
    inp = torch.randn((M, model_dim), dtype=dtype, device="cuda")
    w1 = torch.randn((E, inter_dim * 2, model_dim), dtype=dtype, device="cuda")
    w2 = torch.randn((E, model_dim, inter_dim), dtype=dtype, device="cuda")
    score = torch.randn((M, E), dtype=dtype, device="cuda")
    topk_weights, topk_ids = fused_topk(inp, score, topk, True)
    tq = aiter.get_torch_quant(QuantType.per_1x32)
    w1_qt, w1_scale = tq(w1 * model_dim**-0.5, quant_dtype=dtypes.fp4x2)
    w2_qt, w2_scale = tq(w2 * inter_dim**-0.5, quant_dtype=dtypes.fp4x2)
    w1_qt = w1_qt.view(E, inter_dim * 2, model_dim // 2)
    w2_qt = w2_qt.view(E, model_dim, inter_dim // 2)
    p = {
        "inp": inp,
        "topk_weights": topk_weights,
        "topk_ids": topk_ids,
        "w1_qt": w1_qt,
        "w2_qt": w2_qt,
        "w1_scale": w1_scale,
        "w2_scale": w2_scale,
        "w1": shuffle_weight_a16w4(w1_qt, 16, interleaved),
        "w2": shuffle_weight_a16w4(w2_qt, 16, False),
        "w1_scale_s": shuffle_scale_a16w4(w1_scale, E, interleaved),
        "w2_scale_s": shuffle_scale_a16w4(w2_scale, E, False),
        "bias1": None,
        "bias2": None,
        "gate_mode": GateMode.INTERLEAVE if interleaved else GateMode.SEPARATED,
    }
    if bias:
        p["bias1"] = torch.randn((E, inter_dim * 2), dtype=torch.float32, device="cuda")
        p["bias2"] = torch.randn((E, model_dim), dtype=torch.float32, device="cuda")
    return p


def _run(p, rows, activation, deterministic, **kwargs):
    if deterministic:
        # Deterministic mode takes the activation dtype from the caller.
        kwargs.setdefault("quant_dtype_a", dtypes.fp8)
    return fused_moe(
        p["inp"][rows],
        p["w1"],
        p["w2"],
        p["topk_weights"][rows],
        p["topk_ids"][rows],
        w1_scale=p["w1_scale_s"],
        w2_scale=p["w2_scale_s"],
        quant_type=QuantType.per_1x32,
        activation=activation,
        gate_mode=p["gate_mode"].value,
        bias1=p["bias1"],
        bias2=p["bias2"],
        deterministic=deterministic,
        **kwargs,
    )


def _reference(p, M, model_dim, inter_dim, E, topk, activation, **act_kwargs):
    o1 = torch_moe_stage1(
        p["inp"],
        p["w1_qt"].view(dtypes.fp4x2),
        p["w2_qt"].view(dtypes.fp4x2),
        p["topk_weights"],
        p["topk_ids"],
        dtype=dtypes.bf16,
        activation=activation,
        quant_type=QuantType.per_1x32,
        a1_scale=None,
        w1_scale=p["w1_scale"].view(E, inter_dim * 2, model_dim // 32),
        w1_bias=p["bias1"],
        doweight=False,
        **act_kwargs,
    )
    return torch_moe_stage2(
        o1.view(M, topk, inter_dim),
        p["w1_qt"].view(dtypes.fp4x2),
        p["w2_qt"].view(dtypes.fp4x2),
        p["topk_weights"],
        p["topk_ids"],
        dtype=dtypes.bf16,
        quant_type=QuantType.per_1x32,
        w2_scale=p["w2_scale"].view(E, model_dim, inter_dim // 32),
        a2_scale=None,
        w2_bias=p["bias2"],
        doweight=True,
    )


def _check_batch_invariant(p, out, activation, **kwargs):
    for _ in range(2):
        assert torch.equal(
            _run(p, slice(None), activation, True, **kwargs), out
        ), "differs from run to run"
    for k in _PREFIXES:
        assert torch.equal(
            _run(p, slice(0, k), activation, True, **kwargs), out[:k]
        ), f"first {k} tokens differ from the same tokens in the full batch"
    assert torch.equal(
        _run(p, slice(1000, 1001), activation, True, **kwargs), out[1000:1001]
    ), "a token alone differs from the same token in the full batch"


@_SKIP
@pytest.mark.parametrize(
    "model_dim,inter_dim,E,topk,bias",
    [
        (1024, 512, 32, 4, True),
        (3072, 3072, 32, 4, True),
        (3072, 3072, 128, 4, True),
        (6144, 768, 129, 6, True),
        (6144, 1536, 129, 5, True),
        (6144, 768, 129, 6, False),
    ],
)
def test_deterministic_swiglu_bias(model_dim, inter_dim, E, topk, bias):
    """SwiGLU with clamp, with per-expert biases (gpt-oss shapes, and MiniMax-M3's
    per GPU at TP4 and TP2: 128 routed experts plus a fused shared expert) and
    without them. The stage-1 bias stays in [gate.., up..] order."""
    limit = 7.0
    p = _problem(_M, model_dim, inter_dim, E, topk, bias=bias)
    out = _run(p, slice(None), ActivationType.Swiglu, True, swiglu_limit=limit)
    assert not out.isnan().any().item(), "deterministic output contains NaN"
    ref = _reference(
        p, _M, model_dim, inter_dim, E, topk, ActivationType.Swiglu, swiglu_limit=limit
    )
    # The default also quantizes the activations to MXFP8 at this token count, so
    # it is the accuracy to match.
    default = _run(p, slice(None), ActivationType.Swiglu, False, swiglu_limit=limit)
    err = _err(ref, out, "deterministic")
    assert err <= _ERR_MAX, f"checkAllclose mismatch vs the bf16 reference {err:.3%}"
    ld = _cos_diff(ref.float(), out.float())
    ld_default = _cos_diff(ref.float(), default.float())
    assert (
        ld <= ld_default * 1.1 + 1e-5
    ), f"cos/logits_diff vs the bf16 reference {ld:.3e}, default {ld_default:.3e}"
    _check_batch_invariant(p, out, ActivationType.Swiglu, swiglu_limit=limit)


@_SKIP
@pytest.mark.parametrize(
    "model_dim,inter_dim,E,topk",
    [(1024, 512, 32, 4), (4096, 512, 288, 8), (4096, 512, 256, 6)],
)
def test_deterministic_silu_clamped(model_dim, inter_dim, E, topk):
    """SiLU with a clamp and no bias (GLM-5 and DeepSeek-V4 routed experts, per GPU
    at TP4)."""
    kw = {"swiglu_limit": 10.0}
    p = _problem(_M, model_dim, inter_dim, E, topk, bias=False)
    out = _run(p, slice(None), ActivationType.Silu, True, **kw)
    assert not out.isnan().any().item(), "deterministic output contains NaN"
    ref = _reference(p, _M, model_dim, inter_dim, E, topk, ActivationType.Silu, **kw)
    default = _run(p, slice(None), ActivationType.Silu, False, **kw)
    err = _err(ref, out, "deterministic")
    assert err <= _ERR_MAX, f"checkAllclose mismatch vs the bf16 reference {err:.3%}"
    ld = _cos_diff(ref.float(), out.float())
    ld_default = _cos_diff(ref.float(), default.float())
    assert (
        ld <= ld_default * 1.05 + 1e-5
    ), f"cos/logits_diff vs the bf16 reference {ld:.3e}, default {ld_default:.3e}"
    _check_batch_invariant(p, out, ActivationType.Silu, **kw)


@_SKIP
@pytest.mark.parametrize("M", [1, 8, 64, 300])
def test_deterministic_zero_routing_weights(M):
    """Routes with zero weight must not change a token's result: half the tokens
    keep only their first route. Accuracy as with nonzero weights, and a token
    alone matches the same token in the batch. Dropped routes (topk_ids -1)
    give the same result as zero-weight ones, also when the token's kept route
    is expert 0."""
    shape = (3072, 3072, 128, 4)
    p = _problem(M, *shape)
    # Every token's first route goes to expert 0; the shift keeps a token's
    # experts distinct.
    p["topk_ids"] = (p["topk_ids"] - p["topk_ids"][:, :1]) % shape[2]
    p["topk_weights"][::2, 1:] = 0
    kw = {"swiglu_limit": 7.0}
    out = _run(p, slice(None), ActivationType.Swiglu, True, **kw)
    ref = _reference(p, M, *shape, ActivationType.Swiglu, **kw)
    err = _err(ref, out, f"deterministic, zero routing weights, M={M}")
    assert err <= _ERR_MAX, f"checkAllclose mismatch {err:.3%}"
    ld = _cos_diff(ref.float(), out.float())
    assert ld < 2e-2, f"cos/logits_diff with zero routing weights: {ld:.3e}"
    for i in range(min(M, 4)):
        alone = _run(p, slice(i, i + 1), ActivationType.Swiglu, True, **kw)
        assert torch.equal(alone, out[i : i + 1]), f"token {i} alone differs"
    p["topk_ids"][::2, 1:] = -1
    for unset in (0, -1):  # block_size_M values that mean unset
        dropped = _run(
            p, slice(None), ActivationType.Swiglu, True, block_size_M=unset, **kw
        )
        assert torch.equal(
            dropped, out
        ), "dropped routes differ from zero-weight routes"


@_SKIP
@pytest.mark.parametrize("use_mask", [False, True])
def test_reduction_skips_dropped_routes(use_mask):
    """The stage-2 reduction with skip_dropped leaves out slots whose topk_ids
    are -1 or, with route_experts, at or above it, whose rows are never written
    (NaN here), also together with the expert-parallel mask."""
    from aiter.ops.flydsl.moe_kernels import _run_moe_reduction

    token, topk, model_dim, E = 64, 4, 512, 8
    gen = torch.Generator(device="cuda").manual_seed(0)
    topk_ids = torch.randint(0, E, (token, topk), generator=gen, device="cuda")
    topk_ids[::2, 1:] = -1
    topk_ids[1::4, 0] = -1
    topk_ids[3::4, 1:] = torch.tensor([E, 2 * E, 2**31 - 1], device="cuda")
    topk_ids = topk_ids.to(dtypes.i32)
    # Small integers, so every sum is exact in bf16.
    target = torch.randint(
        1, 9, (token * topk, model_dim), generator=gen, device="cuda"
    ).to(dtypes.bf16)
    keep = (topk_ids >= 0) & (topk_ids < E)
    target[~keep.view(-1)] = float("nan")
    expert_mask = torch.tensor([1, 0] * (E // 2), dtype=dtypes.i32, device="cuda")
    if use_mask:
        keep &= expert_mask[topk_ids.clamp(0, E - 1).long()] != 0
    ref = torch.where(keep[..., None], target.view(token, topk, model_dim).float(), 0)
    out = torch.empty((token, model_dim), dtype=dtypes.bf16, device="cuda")
    _run_moe_reduction(
        target,
        out,
        token,
        topk,
        model_dim,
        expert_mask=expert_mask if use_mask else None,
        topk_ids=topk_ids,
        skip_dropped=True,
        route_experts=E,
    )
    assert torch.equal(out, ref.sum(1).to(dtypes.bf16))


@_SKIP
def test_a16w_stage2_drops_out_of_range_experts(monkeypatch):
    """With skip_dropped_routes, the a16w-mix (bf16 activation) stage 2 in reduce
    mode gives a route with an expert id of E and above the bits of a dropped
    route (-1), whatever its scratch held before."""
    from aiter.ops.flydsl.moe_kernels import flydsl_moe_stage2

    token, topk, model_dim, inter_dim, E, tile_m = 33, 4, 256, 384, 8, 32
    gen = torch.Generator(device="cuda").manual_seed(0)
    w2 = torch.randint(
        0,
        256,
        (E, model_dim, inter_dim // 2),
        generator=gen,
        device="cuda",
        dtype=torch.uint8,
    )
    # e8m0 127 is a scale of 1
    w2_scale = torch.full(
        (E * model_dim, inter_dim // 32), 127, dtype=torch.uint8, device="cuda"
    )
    w2_scale = shuffle_scale_a16w4(w2_scale, E, False)
    scores = torch.rand((token, E), generator=gen, device="cuda")
    topk_ids = scores.topk(topk, dim=-1).indices.to(dtypes.i32)  # distinct per token
    topk_weights = torch.rand((token, topk), generator=gen, device="cuda")
    empty = torch.empty

    def nan_empty(*args, **kwargs):
        out = empty(*args, **kwargs)
        return out.fill_(torch.nan) if out.is_floating_point() else out

    def run(experts):
        ids = topk_ids.clone()
        ids[::3, 1:] = torch.tensor(experts, dtype=dtypes.i32, device="cuda")
        sorted_ids, sorted_weights, sorted_experts, num_valid, _ = (
            fused_moe_module.moe_sorting(
                ids, topk_weights, E, model_dim, dtypes.bf16, tile_m
            )
        )
        rows = sorted_experts.numel() * tile_m
        inter = torch.ones((rows, inter_dim), dtype=dtypes.bf16, device="cuda")
        out = torch.zeros((token, model_dim), dtype=dtypes.bf16, device="cuda")
        with monkeypatch.context() as m:
            m.setattr(torch, "empty", nan_empty)
            flydsl_moe_stage2(
                inter,
                w2,
                sorted_ids,
                sorted_experts,
                num_valid,
                out,
                topk,
                tile_m=tile_m,
                tile_n=256,
                tile_k=128,
                a_dtype="bf16",
                b_dtype="fp4",
                mode="reduce",
                w2_scale=w2_scale,
                sorted_weights=sorted_weights,
                topk_ids=ids,
                skip_dropped_routes=True,
            )
        return out

    want = run([-1, -1, -1])
    assert torch.isfinite(want).all() and want.any()
    assert torch.equal(run([E, 2 * E, 2**31 - 1]), want)


@_SKIP
@pytest.mark.parametrize("capacity,local", [(2, 1), (8, 3), (300, 129)])
def test_deterministic_num_local_tokens(capacity, local):
    """With num_local_tokens below the batch capacity, the local tokens match the
    same tokens run alone."""
    p = _problem(capacity, 1024, 512, 32, 4)
    n_local = torch.tensor([local], dtype=dtypes.i32, device="cuda")
    out = _run(p, slice(None), ActivationType.Swiglu, True, num_local_tokens=n_local)
    alone = _run(p, slice(0, local), ActivationType.Swiglu, True)
    assert torch.equal(out[:local], alone), "local tokens differ"


@_SKIP
def test_deterministic_rejects_unsupported():
    """Configurations the deterministic path cannot run raise instead of running a
    path whose results would depend on the batch."""
    E = 32
    p = _problem(8, 1024, 512, E, 4, bias=False)

    def call(interleaved=True, in_dtype=dtypes.bf16, w2=None, **kw):
        args = {
            "activation": ActivationType.Swiglu,
            "deterministic": True,
            "quant_dtype_a": dtypes.fp8,
            "gate_mode": GateMode.INTERLEAVE.value,
        }
        args.update(kw)
        return fused_moe(
            p["inp"].to(in_dtype),
            shuffle_weight_a16w4(p["w1_qt"], 16, interleaved),
            p["w2"] if w2 is None else w2,
            p["topk_weights"],
            p["topk_ids"],
            w1_scale=shuffle_scale_a16w4(p["w1_scale"], E, interleaved),
            w2_scale=p["w2_scale_s"],
            quant_type=QuantType.per_1x32,
            **args,
        )

    with pytest.raises(ValueError, match="needs quant_dtype_a"):
        call(quant_dtype_a=None)
    with pytest.raises(NotImplementedError, match="SwiGLU or SiLU only"):
        call(activation=ActivationType.Situv2)
    with pytest.raises(NotImplementedError, match="activation dtype"):
        call(quant_dtype_a=dtypes.bf16)
    with pytest.raises(NotImplementedError, match="MXFP8 only"):
        call(quant_dtype_a=dtypes.fp4x2)
    with pytest.raises(NotImplementedError, match="output dtype"):
        call(in_dtype=dtypes.fp16)
    with pytest.raises(NotImplementedError, match="gate/up-interleaved only"):
        call(interleaved=False, gate_mode=GateMode.SEPARATED.value)
    with pytest.raises(NotImplementedError, match="gate/up-interleaved only"):
        call(interleaved=False)
    # The token count picks the tile: 64, the one this batch runs, is refused too.
    for block_m in (64, 128):
        with pytest.raises(NotImplementedError, match=f"block_size_M={block_m} "):
            call(block_size_M=block_m)
    with pytest.raises(NotImplementedError, match="stage-2 activation dtype"):
        call(quant_dtype_a2=dtypes.fp4x2)
    with pytest.raises(NotImplementedError, match="hidden padding"):
        call(hidden_pad=256)
    with pytest.raises(NotImplementedError, match="intermediate padding"):
        call(
            intermediate_pad=256,
            bias2=torch.zeros((E, 1024), dtype=torch.float32, device="cuda"),
        )
    with pytest.raises(NotImplementedError, match="not both preshuffled"):
        call(w2=p["w2_qt"])

    q = _problem(8, 384, 512, E, 4, bias=False)
    with pytest.raises(NotImplementedError, match="hidden size 384"):
        fused_moe(
            q["inp"],
            q["w1"],
            q["w2"],
            q["topk_weights"],
            q["topk_ids"],
            w1_scale=q["w1_scale_s"],
            w2_scale=q["w2_scale_s"],
            quant_type=QuantType.per_1x32,
            activation=ActivationType.Swiglu,
            gate_mode=GateMode.INTERLEAVE.value,
            deterministic=True,
            quant_dtype_a=dtypes.fp8,
        )

    # Widths the MXFP8 activation quantizer cannot take at small batches.
    for model_dim, inter_dim in ((8704, 512), (1024, 8704)):
        q = _problem(8, model_dim, inter_dim, 4, 2, bias=False)
        with pytest.raises(NotImplementedError, match="at most 8192"):
            _run(q, slice(None), ActivationType.Swiglu, True)


# bf16 weights (QuantType.No) on gfx942. The activations stay bf16, and every
# element must be within rounding of a reference that rounds where the kernels
# round (_bf16_oracle).
_BF16_SKIP = pytest.mark.skipif(
    get_gfx_runtime() != "gfx942",
    reason="fused_moe(deterministic=True) with bf16 weights requires gfx942",
)
# Hidden, intermediate, experts, topk. One shape: each new one builds its own kernels.
_BF16_SHAPE = (2048, 768, 128, 8)
# One token, and the last and first token count around where the deterministic tile
# height grows (192 and 480) and where the sort changes kernels (9, 512 and 2,048).
_BF16_PREFIXES = (1, 8, 9, 191, 192, 479, 480, 511, 512, 2047, 2048)
_INF = float("inf")
# One bf16 ulp is at most this fraction of the value.
_ULP = 2.0**-7
# See _bf16_oracle.
_FLIP_SIGMAS = 1.0
_NONE_FOUND = {"repeat": [], "batch": []}


def _bf16_problem(M, model_dim, inter_dim, E, topk):
    """Inputs, weights and routes: topk distinct experts per token with fp32
    weights summing to one."""
    torch.manual_seed(0)
    torch.cuda.manual_seed(0)
    inp = torch.randn((M, model_dim), device="cuda").to(dtypes.bf16)
    # Gate/up projections of about 4 standard deviations, so clamps at 7 and 10
    # bind on a few percent of the elements.
    w1 = (
        torch.randn((E, inter_dim * 2, model_dim), device="cuda")
        * (4.0 / model_dim**0.5)
    ).to(dtypes.bf16)
    w2 = (torch.randn((E, model_dim, inter_dim), device="cuda") / inter_dim**0.5).to(
        dtypes.bf16
    )
    topk_ids = torch.rand((M, E), device="cuda").argsort(dim=1)[:, :topk]
    topk_weights = torch.rand((M, topk), device="cuda") + 0.1
    return {
        "inp": inp,
        "w1_raw": w1,
        "w2_raw": w2,
        "w1": shuffle_weight(w1),
        "w2": shuffle_weight(w2),
        "topk_weights": topk_weights / topk_weights.sum(dim=1, keepdim=True),
        "topk_ids": topk_ids.to(dtypes.i32),
    }


def _bf16_run(p, rows, deterministic, activation=ActivationType.Silu, **kwargs):
    return fused_moe(
        p["inp"][rows],
        p["w1"],
        p["w2"],
        p["topk_weights"][rows],
        p["topk_ids"][rows],
        activation=activation,
        quant_type=QuantType.No,
        deterministic=deterministic,
        **kwargs,
    )


def _bf16_bits(out, rows, model_dim):
    """The bits of a result, once it is checked to be a contiguous bf16
    [rows, model_dim] tensor (torch.equal on values would take -0 for +0)."""
    assert out.dtype == dtypes.bf16, f"result dtype {out.dtype}"
    assert tuple(out.shape) == (rows, model_dim), f"result shape {tuple(out.shape)}"
    assert out.is_contiguous(), "result not contiguous"
    return out.view(torch.int16)


def _leave_nan_in_freed_memory(elements):
    """Fill memory that the next call's allocations will reuse with bf16 NaN."""
    torch.full((elements,), torch.nan, dtype=dtypes.bf16, device="cuda")


def _use_two_stage_launch(monkeypatch, stage1_name=None):
    """Run bf16 deterministic calls on the generic two-stage path. stage1_name maps
    a call's tile height to another stage-1 kernel, or to None to keep the pinned
    one. Returns the list the calls' tile heights are added to. Only the legacy code
    reads the patched metadata: the calls run in `moev2_hooks.legacy_only`."""
    metadata = fused_moe_module._deterministic_bf16_metadata
    used = []

    def two_stage(block_m, activation):
        used.append(block_m)
        m = metadata(block_m, activation)
        name = stage1_name(block_m) if stage1_name else None
        stage1 = functools.partial(m.stage1, kernelName=name) if name else m.stage1
        return dataclasses.replace(m, stage1=stage1, full_impl=None)

    monkeypatch.setattr(fused_moe_module, "_deterministic_bf16_metadata", two_stage)
    return used


def _act_limit(activation, limit):
    """The clamp a call asks for: None for an unclamped SiLU or SwiGLU."""
    if activation == ActivationType.Swiglu:
        return 7.0 if not limit else (None if limit == _INF else limit)
    return None if not limit or limit == _INF else limit


def _activation(gate, up, activation, limit):
    if limit is not None:
        gate = gate.clamp(max=limit)
        up = up.clamp(min=-limit, max=limit)
    if activation == ActivationType.Swiglu:
        return gate * torch.sigmoid(1.702 * gate) * (up + 1.0)
    return F.silu(gate) * up


def _bf16_oracle(p, activation, limit):
    """fp64 MoE rounded to bf16 where the kernels round, and a tolerance for each
    element; also the unrounded fp64 result.

    The kernels accumulate both GEMMs in fp32 and round three times: the
    activation h, each route's weighted output r_k = w_k * (h_k @ W2^T), and
    the sum of the routes, added in slot order in fp32. ``staged`` rounds at the
    same points, so it and the kernel differ only where the kernel's fp32 value
    and the fp64 one land on different sides of a rounding boundary. Each such
    difference is one ulp, at most 2**-7 of the value:

    * the sum, and each r_k: 2**-7 * (|out| + sum_k |r_k|);
    * h: few elements round the other way and their signs are independent, so an
      output element moves by less than
      2**-7 * sum_k w_k * sqrt(sum_j (h_kj * W2_ij)**2), the standard deviation
      if every h element moved one ulp; _FLIP_SIGMAS of them are allowed.

    On MI300X the kernel stays within 0.32 of this tolerance (0.50 without the h
    term), while a row 3% off exceeds it somewhere in every row (by 1.28x at
    least), and 99.6% of its elements equal ``staged`` exactly.

    A dropped route (id -1) contributes zero.
    """
    limit = _act_limit(activation, limit)
    inp, w1, w2 = p["inp"], p["w1_raw"], p["w2_raw"]
    ids, weights = p["topk_ids"], p["topk_weights"]
    M, model_dim = inp.shape
    topk = ids.shape[1]
    zeros = functools.partial(torch.zeros, dtype=torch.float64, device=inp.device)
    routes = zeros((M, topk, model_dim))
    flip = zeros((M, model_dim))
    ref = zeros((M, model_dim))
    for expert in range(w1.shape[0]):
        rows, slots = torch.where(ids == expert)
        if rows.numel() == 0:
            continue
        gate, up = F.linear(inp[rows].double(), w1[expert].double()).chunk(2, dim=-1)
        hidden = _activation(gate, up, activation, limit)
        w = weights[rows, slots, None].double()
        down = w2[expert].double()
        ref.index_add_(0, rows, F.linear(hidden, down) * w)
        hidden = hidden.to(dtypes.bf16).double()
        routes[rows, slots] = (F.linear(hidden, down) * w).to(dtypes.bf16).double()
        flip.index_add_(0, rows, F.linear(hidden * hidden, down * down).sqrt() * w)
    staged = routes.sum(dim=1).to(dtypes.bf16).double()
    tol = _ULP * (staged.abs() + routes.abs().sum(dim=1) + _FLIP_SIGMAS * flip)
    return {"staged": staged, "tol": tol, "ref": ref}


def _beyond_rounding(out, oracle):
    """Elements of ``out`` outside the oracle's tolerance (NaN included)."""
    return ~((out.double() - oracle["staged"]).abs() <= oracle["tol"])


def _assert_within_rounding(out, oracle, what=""):
    """Every element within its tolerance, and at least 99% equal to the
    reference rounded to bf16."""
    bad = _beyond_rounding(out, oracle)
    n = int(bad.sum())
    if n:
        r, c = bad.nonzero()[0].tolist()
        raise AssertionError(
            f"{what}{n} elements beyond rounding of the reference; first [{r}, {c}]: "
            f"{out[r, c].item()} vs {oracle['staged'][r, c].item()} "
            f"(tolerance {oracle['tol'][r, c].item():.3e})"
        )
    exact = (out.double() == oracle["staged"]).double().mean().item()
    assert exact >= 0.99, f"{what}only {exact:.2%} of elements equal the reference"


def _check_accuracy(p, out, activation, limit):
    """Within rounding of the reference with the clamp the call asks for, and
    not of the unclamped one when there is a clamp."""
    _assert_within_rounding(out, _bf16_oracle(p, activation, limit))
    if _act_limit(activation, limit) is not None:
        n = int(_beyond_rounding(out, _bf16_oracle(p, activation, _INF)).sum())
        assert n >= 100, f"clamp not applied: {n} elements differ from no clamp"


def _bf16_mismatches(
    p, out, deterministic, prefixes=_BF16_PREFIXES, alone=(1000,), **kw
):
    """The calls whose bits differ from ``out``, the full batch's result:
    "repeat" for repeats of the full batch, "batch" for leading slices of it
    and tokens alone."""
    M, model_dim = out.shape
    want = _bf16_bits(out, M, model_dim)
    found = {"repeat": [], "batch": []}
    for i in range(2):
        got = _bf16_bits(_bf16_run(p, slice(None), deterministic, **kw), M, model_dim)
        if not torch.equal(got, want):
            found["repeat"].append(f"call {i + 2}")
    for k in prefixes:
        got = _bf16_bits(_bf16_run(p, slice(0, k), deterministic, **kw), k, model_dim)
        if not torch.equal(got, want[:k]):
            found["batch"].append(f"first {k} tokens")
    for i in alone:
        got = _bf16_bits(
            _bf16_run(p, slice(i, i + 1), deterministic, **kw), 1, model_dim
        )
        if not torch.equal(got, want[i : i + 1]):
            found["batch"].append(f"token {i} alone")
    return found


@_BF16_SKIP
@pytest.mark.parametrize("limit", [None, 7.0, 10.0])
def test_bf16_silu(limit):
    """SiLU without a clamp and with two clamps. The clamp is a kernel argument, so
    the second one checks its value and repeats, not every batch size again."""
    p = _bf16_problem(_M, *_BF16_SHAPE)
    kw = {"swiglu_limit": limit}
    out = _bf16_run(p, slice(None), True, **kw)
    _check_accuracy(p, out, ActivationType.Silu, limit)
    prefixes = () if limit == 10.0 else _BF16_PREFIXES
    assert _bf16_mismatches(p, out, True, prefixes=prefixes, **kw) == _NONE_FOUND


@_BF16_SKIP
def test_bf16_swiglu():
    """SwiGLU at its default clamp, 7."""
    p = _bf16_problem(_M, *_BF16_SHAPE)
    out = _bf16_run(p, slice(None), True, activation=ActivationType.Swiglu)
    _check_accuracy(p, out, ActivationType.Swiglu, None)
    found = _bf16_mismatches(p, out, True, activation=ActivationType.Swiglu)
    assert found == _NONE_FOUND


@_BF16_SKIP
def test_bf16_batch_check_finds_batch_dependence(monkeypatch):
    """Negative control: with another stage-1 K structure on the 64-row tile, calls
    repeat exactly and stay accurate but a token's bits depend on the batch, and
    the batch check finds it. The default path cannot show this: it does not
    repeat either."""
    kw2 = "flydsl_moe1_abf16_wbf16_bf16_t64x32x128_bnt0_kw2"
    _use_two_stage_launch(monkeypatch, lambda block_m: kw2 if block_m == 64 else None)
    p = _bf16_problem(_M, *_BF16_SHAPE)
    with moev2_hooks.legacy_only():
        out = _bf16_run(p, slice(None), True)
        _check_accuracy(p, out, ActivationType.Silu, None)
        found = _bf16_mismatches(p, out, True)
    assert found["repeat"] == [], "the control does not repeat"
    assert found["batch"], "the batch check missed a batch-dependent kernel choice"


@_BF16_SKIP
@pytest.mark.parametrize("limit", [None, 7.0])
def test_bf16_direct_launch_matches_two_stage(monkeypatch, limit):
    """The whole-MoE launch gives the bits of the generic two-stage path with the
    same launchers, also into a caller's output and with num_local_tokens. The token
    counts reach every tile height (16, 32 and 64 rows)."""
    from aiter.ops.flydsl import moe_bf16_deterministic, moe_kernels
    from aiter.ops.flydsl.kernels import moe_2stage_a16wmix

    launched = []

    def record(module, name):
        run = getattr(module, name)

        def recorded(exe, *args, **kwargs):
            launched.append(exe)
            return run(exe, *args, **kwargs)

        monkeypatch.setattr(module, name, recorded)

    record(moe_bf16_deterministic, "_run_compiled")
    record(moe_2stage_a16wmix, "_run_compiled")
    record(moe_kernels, "_dispatch_compiled")

    capacity, local = 600, 129
    model_dim = _BF16_SHAPE[0]
    p = _bf16_problem(capacity, *_BF16_SHAPE)
    n_local = torch.tensor([local], dtype=dtypes.i32, device="cuda")

    def results():
        buf = torch.empty((capacity, model_dim), dtype=dtypes.bf16, device="cuda")
        kw = {"swiglu_limit": limit}
        outs = [_bf16_run(p, slice(0, k), True, **kw) for k in (1, 64, 300, capacity)]
        outs.append(_bf16_run(p, slice(None), True, output=buf, **kw))
        assert outs[-1].data_ptr() == buf.data_ptr(), "output= not used"
        outs.append(_bf16_run(p, slice(None), True, num_local_tokens=n_local, **kw))
        return [_bf16_bits(o, o.shape[0], model_dim) for o in outs]

    direct = results()
    direct_launchers = launched[:]
    launched.clear()
    used = _use_two_stage_launch(monkeypatch)
    with moev2_hooks.legacy_only():
        generic = results()
    assert len(used) == len(generic)
    # Three launches a call. A launcher of its own would compile the kernel again.
    assert len(launched) == 3 * len(generic)
    assert all(a is b for a, b in zip(direct_launchers, launched, strict=True))
    for i, (a, b) in enumerate(zip(direct, generic)):
        assert torch.equal(a, b), f"call {i} differs from the two-stage path"


@_BF16_SKIP
@pytest.mark.parametrize("deterministic", [True, False])
def test_bf16_sorted_intermediate_past_4gib(deterministic):
    """Stage 1 stores past 4 GiB of sorted intermediate (67,000 tokens at
    intermediate 4,096: 1.02 * 2**32 bytes), where a 32-bit store offset wraps.
    Every checked token has a route to the last expert, whose rows are all there.
    The default path shares the stage-1 kernel, so it is checked too (its bf16
    atomic adds are not staged, so against the unrounded fp64 result)."""
    M, model_dim, inter_dim, E = 67000, 2048, 4096, 128
    p = _bf16_problem(M, model_dim, inter_dim, E, 8)
    checked = (slice(0, 64), slice(M // 2, M // 2 + 64), slice(M - 64, M))
    for rows in checked:
        ids = p["topk_ids"][rows]
        ids[~(ids == E - 1).any(dim=1), 0] = E - 1
    rows_before = int((p["topk_ids"] != E - 1).sum())
    assert rows_before * inter_dim * 2 >= 2**32, "the last expert starts below 4 GiB"
    kw = {"swiglu_limit": 7.0}
    out = _bf16_run(p, slice(None), deterministic, **kw)
    for rows in checked:
        sub = {
            k: v[rows] if k in ("inp", "topk_ids", "topk_weights") else v
            for k, v in p.items()
        }
        oracle = _bf16_oracle(sub, ActivationType.Silu, 7.0)
        if deterministic:
            _assert_within_rounding(out[rows], oracle, f"rows {rows}: ")
            alone = _bf16_bits(_bf16_run(p, rows, True, **kw), 64, model_dim)
            assert torch.equal(alone, _bf16_bits(out[rows], 64, model_dim)), f"{rows}"
        else:
            err = (out[rows].double() - oracle["ref"]).abs()
            n = int((~(err <= oracle["tol"])).sum())
            assert n == 0, f"rows {rows}: {n} elements off the fp64 reference"
    del out
    torch.cuda.empty_cache()


@_BF16_SKIP
def test_bf16_zero_and_dropped_routes():
    """Routes with zero weight must not change a token's result: half the tokens
    keep only their first route, which goes to expert 0. Dropped routes
    (topk_ids -1) give the same bits as zero-weight ones whatever their weight,
    and a token whose routes are all dropped gives zeros."""
    M = 300
    p = _bf16_problem(M, *_BF16_SHAPE)
    model_dim, _, E, _ = _BF16_SHAPE
    # The shift keeps a token's experts distinct.
    p["topk_ids"] = (p["topk_ids"] - p["topk_ids"][:, :1]) % E
    p["topk_weights"][::2, 1:] = 0
    kw = {"swiglu_limit": 7.0}
    out = _bf16_run(p, slice(None), True, **kw)
    _check_accuracy(p, out, ActivationType.Silu, 7.0)
    want = _bf16_bits(out, M, model_dim)
    assert _bf16_mismatches(p, out, True, prefixes=(), alone=range(4), **kw) == (
        _NONE_FOUND
    )
    p["topk_ids"][::2, 1:] = -1
    got = _bf16_bits(_bf16_run(p, slice(None), True, **kw), M, model_dim)
    assert torch.equal(got, want), "dropped routes differ from zero-weight routes"
    p["topk_weights"][::2, 1:] = 0.5
    got = _bf16_bits(_bf16_run(p, slice(None), True, **kw), M, model_dim)
    assert torch.equal(got, want), "a dropped route's weight changes the result"
    p["topk_ids"][-1] = -1
    got = _bf16_bits(_bf16_run(p, slice(None), True, **kw), M, model_dim)
    assert torch.equal(got[:-1], want[:-1]), "dropping a token changes others"
    assert not got[-1].any().item(), "a token with every route dropped is not 0"


@_BF16_SKIP
@pytest.mark.parametrize("two_stage", [False, True])
def test_bf16_out_of_range_experts_are_dropped(monkeypatch, two_stage):
    """The sort leaves out expert ids of E and above, so their routes are never
    written: they must give the bits of a dropped route (-1), whatever the memory
    the call is given held before."""
    pinned = contextlib.nullcontext()
    if two_stage:
        _use_two_stage_launch(monkeypatch)
        pinned = moev2_hooks.legacy_only()
    model_dim, _, E, topk = _BF16_SHAPE
    with pinned:
        for M in (1, 64, 300):
            p = _bf16_problem(M, *_BF16_SHAPE)
            p["topk_ids"][0, 3] = -1
            want = _bf16_bits(_bf16_run(p, slice(None), True), M, model_dim).clone()
            for expert in (E, 2 * E, 2**31 - 1):
                p["topk_ids"][0, 3] = expert
                _leave_nan_in_freed_memory(8 * M * topk * model_dim)
                got = _bf16_bits(_bf16_run(p, slice(None), True), M, model_dim)
                assert torch.equal(got, want), f"{M} tokens, expert id {expert}"


@_BF16_SKIP
@pytest.mark.parametrize("capacity,local", [(8, 0), (300, 129)])
def test_bf16_num_local_tokens(capacity, local):
    """With num_local_tokens below the batch capacity, the local tokens match the
    same tokens run alone and the rest of the output is +0, whatever the memory
    the call is given held before."""
    model_dim, _, _, topk = _BF16_SHAPE
    p = _bf16_problem(capacity, *_BF16_SHAPE)
    n_local = torch.tensor([local], dtype=dtypes.i32, device="cuda")
    alone = _bf16_run(p, slice(0, local), True) if local else None
    for _ in range(2):
        _leave_nan_in_freed_memory(8 * capacity * topk * model_dim)
        got = _bf16_bits(
            _bf16_run(p, slice(None), True, num_local_tokens=n_local),
            capacity,
            model_dim,
        )
        if local:
            assert torch.equal(got[:local], _bf16_bits(alone, local, model_dim))
        assert not got[local:].any().item(), "rows past the local tokens are not +0"


@_BF16_SKIP
def test_bf16_topk_above_128():
    """Route slots 128 and above (the sorted ids keep the slot in 8 bits), with
    and without num_local_tokens, whose sort padding carries slot topk."""
    model_dim, inter_dim, E, topk = 128, 128, 256, 130
    M, local = 5, 3
    p = _bf16_problem(M, model_dim, inter_dim, E, topk)
    out = _bf16_run(p, slice(None), True)
    _check_accuracy(p, out, ActivationType.Silu, None)
    assert (
        _bf16_mismatches(p, out, True, prefixes=(1, 3), alone=range(M)) == _NONE_FOUND
    )
    n_local = torch.tensor([local], dtype=dtypes.i32, device="cuda")
    got = _bf16_bits(
        _bf16_run(p, slice(None), True, num_local_tokens=n_local), M, model_dim
    )
    assert torch.equal(got[:local], _bf16_bits(out, M, model_dim)[:local])
    assert not got[local:].any().item(), "rows past the local tokens are not +0"


@_BF16_SKIP
def test_bf16_route_views():
    """A column slice of topk_ids or topk_weight, which the sort would read as if it
    were dense, is refused; its contiguous copy and a row slice are not."""
    M, first = 64, 8
    model_dim, _, _, topk = _BF16_SHAPE
    p = _bf16_problem(M, *_BF16_SHAPE)
    want = _bf16_bits(_bf16_run(p, slice(None), True), M, model_dim)
    for key, name in (("topk_ids", "topk_ids"), ("topk_weights", "topk_weight")):
        view = torch.cat([p[key], p[key]], dim=1)[:, :topk]
        assert not view.is_contiguous()
        with pytest.raises(NotImplementedError, match=f"non-contiguous {name}"):
            _bf16_run({**p, key: view}, slice(None), True)
        out = _bf16_run({**p, key: view.contiguous()}, slice(None), True)
        assert torch.equal(_bf16_bits(out, M, model_dim), want), name
    rows = slice(first, M)
    assert p["topk_ids"][rows].is_contiguous()
    got = _bf16_bits(_bf16_run(p, rows, True), M - first, model_dim)
    assert torch.equal(got, want[first:]), "a row slice differs"


@_BF16_SKIP
def test_bf16_rejects_unsupported(monkeypatch):
    """Configurations the deterministic path cannot run raise instead of running a
    path whose results would depend on the batch or be wrong."""
    E, model_dim, inter_dim = 4, 256, 128
    p = _bf16_problem(8, model_dim, inter_dim, E, 2)

    def call(w1=None, w2=None, inp=None, **kw):
        args = {"deterministic": True, "quant_type": QuantType.No}
        args.update(kw)
        return fused_moe(
            p["inp"] if inp is None else inp,
            p["w1"] if w1 is None else w1,
            p["w2"] if w2 is None else w2,
            p["topk_weights"],
            p["topk_ids"],
            **args,
        )

    def rejects(match, **kw):
        with pytest.raises(NotImplementedError, match=match):
            call(**kw)

    fp16 = {
        "inp": p["inp"].half(),
        "w1": shuffle_weight(p["w1_raw"].half()),
        "w2": shuffle_weight(p["w2_raw"].half()),
    }
    rejects(r"weights torch.float16 \(bf16 only\)", **fp16)
    rejects(r"input dtype torch.float16 \(bf16 only\)", inp=fp16["inp"])
    rejects(r"requires w2.dtype == w1.dtype", w2=fp16["w2"])
    rejects(r"output dtype torch.float16", dtype=dtypes.fp16)
    rejects(r"activation dtype .* \(bf16 only\)", quant_dtype_a=dtypes.fp8)
    rejects(r"stage-2 activation dtype", quant_dtype_a2=dtypes.fp8)
    rejects("SwiGLU or SiLU only", activation=ActivationType.Gelu)
    rejects("separated only", gate_mode=GateMode.INTERLEAVE.value)
    rejects("not both preshuffled", w2=p["w2_raw"])
    layout = r"not shuffled with shuffle_weight\(w, layout=\(16, 16\)\)"
    rejects(layout, w2=shuffle_weight(p["w2_raw"], layout=(32, 16)))
    rejects(
        layout,
        w1=shuffle_weight(p["w1_raw"], is_guinterleave=True, gate_up=True),
    )
    rejects("non-g1u1", w1=shuffle_weight(p["w1_raw"][:, :inter_dim].contiguous()))
    rejects("doweight_stage1", doweight_stage1=True)
    rejects(
        "expert-parallel masking",
        expert_mask=torch.ones(E, dtype=dtypes.i32, device="cuda"),
    )
    rejects(
        "prequantized activations",
        a1_scale=torch.ones(1, dtype=torch.float32, device="cuda"),
    )
    for block_m in (16, 32):  # 16 is the tile this call uses
        rejects(f"block_size_M={block_m} .leave it unset", block_size_M=block_m)
    rejects("padding", hidden_pad=128)
    rejects("padding", intermediate_pad=128)
    rejects("not on the input's cuda:0", w1=shuffle_weight(p["w1_raw"].cpu()))
    rejects("not on the input's cuda:0", w2=shuffle_weight(p["w2_raw"].cpu()))
    for activation in (ActivationType.Silu, ActivationType.Swiglu):
        for limit in (-1.0, float("nan")):
            with pytest.raises(ValueError, match="swiglu_limit must be non-negative"):
                call(activation=activation, swiglu_limit=limit)
    rejects(
        "per-expert bias",
        bias1=torch.zeros((E, 2 * inter_dim), dtype=torch.float32, device="cuda"),
    )
    with pytest.raises(ValueError, match=r"shapes: hidden_states \(8, 128\)"):
        call(inp=p["inp"][:, :128].contiguous())
    q = _bf16_problem(8, 192, inter_dim, E, 2)
    rejects("hidden size 192", inp=q["inp"], w1=q["w1"], w2=q["w2"])
    monkeypatch.setattr(fused_moe_module, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(deterministic_module, "get_gfx_runtime", lambda: "gfx950")
    rejects("gfx942 only")


def test_bf16_shape_check():
    """Tensors whose shapes disagree are refused, on any GPU arch: the kernels take
    raw addresses and would read past the smaller one."""
    M, model_dim, inter_dim, E, topk = 4, 256, 128, 3, 2
    shapes = {
        "hidden_states": (M, model_dim),
        "w1": (E, 2 * inter_dim, model_dim),
        "w2": (E, model_dim, inter_dim),
        "topk_ids": (M, topk),
        "topk_weight": (M, topk),
    }

    def check(**changed):
        tensors = {k: torch.empty(v) for k, v in {**shapes, **changed}.items()}
        deterministic_module._check_deterministic_bf16_shapes(
            **tensors, model_dim=model_dim, inter_dim=inter_dim
        )

    check()
    for name, shape in (
        ("hidden_states", (M, model_dim // 2)),
        ("hidden_states", (M - 1, model_dim)),
        ("w1", (E, 2 * inter_dim, model_dim // 2)),
        ("w2", (E - 1, model_dim, inter_dim)),
        ("topk_weight", (M, topk - 1)),
        ("topk_weight", (M - 1, topk)),
    ):
        with pytest.raises(ValueError, match=rf"shapes: {name} \({shape[0]}, "):
            check(**{name: shape})


def test_bf16_guard_limits(monkeypatch):
    """The guard's bounds, on any GPU arch: top-k at most 255 (the sorted ids keep
    the slot in 8 bits), the input under 2**31 bytes and the per-route output
    and each expert's w1 under 2**32 (32-bit offsets), weights in the (16, 16)
    layout unpadded, every tensor on the current GPU, and one int32 local count."""
    monkeypatch.setattr(fused_moe_module, "get_gfx_runtime", lambda: "gfx942")
    monkeypatch.setattr(deterministic_module, "get_gfx_runtime", lambda: "gfx942")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    cpu, gpu = torch.device("cpu"), torch.device("cuda", 0)
    check = deterministic_module._check_deterministic_bf16_supported
    weight = types.SimpleNamespace(
        is_shuffled=True,
        aiter_shuffle_layout=(16, 16),
        aiter_shuffle_is_guinterleave=False,
        device=gpu,
    )
    route = types.SimpleNamespace(is_contiguous=lambda: True, device=gpu)
    base = {
        "dtype": dtypes.bf16,
        "input_dtype": dtypes.bf16,
        "input_device": gpu,
        "q_dtype_w": dtypes.bf16,
        "q_dtype_a": None,
        "q_dtype_a2": None,
        "activation": ActivationType.Silu,
        "swiglu_limit": None,
        "gate_mode": GateMode.SEPARATED,
        "w1": weight,
        "w2": weight,
        "is_g1u1": True,
        "doweight_stage1": False,
        "expert_mask": None,
        "stage2_scatter": None,
        "a1_scale": None,
        "a2_scale": None,
        "block_size_M": None,
        "topk_ids": route,
        "topk_weight": route,
        "num_local_tokens": None,
        "tokens": 16,
        "topk": 8,
        "model_dim": 2048,
        "inter_dim": 768,
        "hidden_pad": 0,
        "intermediate_pad": 0,
        "has_bias": False,
    }

    def rejects(match, **kw):
        with pytest.raises(NotImplementedError, match=match):
            check(**{**base, **kw})

    check(**base)

    def on(device):
        tensors = {"w1": weight, "w2": weight, "topk_ids": route, "topk_weight": route}
        moved = {
            k: types.SimpleNamespace(**{**vars(t), "device": device})
            for k, t in tensors.items()
        }
        return {**moved, "input_device": device}

    def count(device=gpu, dtype=dtypes.i32, elements=1):
        return types.SimpleNamespace(device=device, dtype=dtype, numel=lambda: elements)

    check(**{**base, "num_local_tokens": count()})
    rejects(r"input on cpu \(GPU only\)", **on(cpu))
    rejects("input on cuda:1, which is not", **on(torch.device("cuda", 1)))
    rejects(
        "num_local_tokens not on the input's cuda:0",
        num_local_tokens=count(device=cpu),
    )
    one_int32 = r"elements \(one int32 only\)"
    rejects(f"1 torch.float32 {one_int32}", num_local_tokens=count(dtype=torch.float32))
    rejects(f"0 torch.int32 {one_int32}", num_local_tokens=count(elements=0))
    # Untagged (legacy) shuffled weights are taken to be (16, 16).
    untagged = types.SimpleNamespace(is_shuffled=True, device=weight.device)
    check(**{**base, "w1": untagged})
    check(**{**base, "topk": 255})
    rejects(r"top-k 256 \(at most 255\)", topk=256)
    # Per-route output: tokens * 8 * 2048 * 2 bytes reaches 2**32 at 131,072.
    check(**{**base, "tokens": 131071})
    rejects(r"per-route output 4294967296 bytes", tokens=131072)
    # The sorted intermediate has no limit (stage 1 stores it per m-block).
    check(**{**base, "model_dim": 128, "inter_dim": 4096, "tokens": 66000})
    # Input: tokens * 8192 * 2 bytes reaches 2**31 at 131,072 (binding at top-k 1).
    wide = {"model_dim": 8192, "topk": 1}
    check(**{**base, **wide, "tokens": 131071})
    rejects(r"input 2147483648 bytes", **wide, tokens=131072)
    # w1 per expert: 2 * inter * 32768 * 2 bytes reaches 2**32 at 32,768.
    wide = {"model_dim": 32768, "topk": 1, "tokens": 1}
    check(**{**base, **wide, "inter_dim": 32640})
    rejects(r"w1 per expert 4294967296 bytes", **wide, inter_dim=32768)
    rejects("stage2_scatter", stage2_scatter=object())
    for attrs in (
        {"aiter_shuffle_layout": (32, 16)},
        {"aiter_shuffle_is_guinterleave": True},
        {"gate_up_interleave": True},
        {"aiter_original_k": 2000, "aiter_padded_k": 2048},
    ):
        w = types.SimpleNamespace(**{**vars(weight), **attrs})
        rejects("not shuffled with shuffle_weight", w2=w)
    # pad_k_to that pads nothing keeps the layout.
    w = types.SimpleNamespace(
        **vars(weight), aiter_original_k=2048, aiter_padded_k=2048
    )
    check(**{**base, "w1": w})


def test_stage2_compile_helper_builds_bf16_reduce(monkeypatch):
    """compile_flydsl_moe_stage2 builds the reduce epilogue a registered bf16
    reduce name asks for, as the runtime path does."""
    from flydsl.runtime import device

    from aiter.ops.flydsl import moe_kernels
    from aiter.ops.flydsl.kernels.moe_2stage_a16wmix import gemm2

    calls = []
    monkeypatch.setattr(
        gemm2, "compile_gemm2_a16w4_port", lambda **kw: calls.append(kw)
    )
    monkeypatch.setattr(device, "get_rocm_arch", lambda: "gfx942")
    for mode in ("reduce", "atomic"):
        moe_kernels.compile_flydsl_moe_stage2(
            model_dim=2048,
            inter_dim=768,
            experts=128,
            topk=8,
            tile_m=16,
            tile_n=128,
            tile_k=128,
            doweight_stage2=False,
            a_dtype="bf16",
            b_dtype="bf16",
            out_dtype="bf16",
            mode=mode,
        )
    assert [(c["epilog"], c["topk"], c["w_dtype"]) for c in calls] == [
        ("reduce", 8, "bf16"),
        ("atomic", 8, "bf16"),
    ]


def test_bf16_deterministic_names_registered_but_not_searched():
    """The a16w16 names deterministic mode pins (stage 1 ``_xcd1``, stage 2
    reduce) are registered; the lists the tuner and moev2 search leave them out."""
    from aiter.ops.flydsl.moe_kernels import (
        get_flydsl_kernel_params,
        get_flydsl_stage1_kernels_a16w16,
        get_flydsl_stage2_kernels_a16w16,
    )

    for tile_m in (16, 32, 64):
        params = get_flydsl_kernel_params(
            f"flydsl_moe2_abf16_wbf16_bf16_t{tile_m}x128x128_reduce"
        )
        assert params is not None and params["mode"] == "reduce"
    for name in ("t128x128x128_reduce", "t32x128x256_reduce"):
        assert get_flydsl_kernel_params(f"flydsl_moe2_abf16_wbf16_bf16_{name}") is None
    for tile in ("t16x128x128", "t32x128x128", "t64x128x128_bnt0"):
        name = f"flydsl_moe1_abf16_wbf16_bf16_{tile}_xcd1"
        assert get_flydsl_kernel_params(name)["xcd_swizzle"] == 1
    searched = get_flydsl_stage1_kernels_a16w16("bf16")
    assert searched and not any(k["xcd_swizzle"] for k in searched.values())
    searched = get_flydsl_stage2_kernels_a16w16("bf16")
    assert searched and all(k["mode"] == "atomic" for k in searched.values())


@benchmark()
def test_fused_moe_mxfp4(token, model_dim, inter_dim, E, topk):
    """Latency of the default and the deterministic path (SwiGLU, clamp 7, biases),
    each checked against the torch reference."""
    p = _problem(token, model_dim, inter_dim, E, topk)
    kw = {"swiglu_limit": 7.0}
    ref = _reference(
        p, token, model_dim, inter_dim, E, topk, ActivationType.Swiglu, **kw
    )
    candidates = {"default": False, "deterministic": True}

    # gate/up and down projections; MXFP4 weights (plus 1/32 E8M0 scales) of the
    # experts the tokens use, bf16 activations in and out.
    flops = 2 * token * topk * 3 * model_dim * inter_dim
    used = p["topk_ids"].unique().numel()
    nbytes = used * 3 * model_dim * inter_dim * (1 / 2 + 1 / 32) + 2 * (
        2 * token * model_dim
    )

    ret = {"gfx": get_gfx_runtime()}
    for name, deterministic in candidates.items():
        # One copy of the arguments: rotating copies of every expert's weights
        # would not fit, and the weights exceed the caches anyway.
        out, us = run_perftest(
            _run,
            p,
            slice(None),
            ActivationType.Swiglu,
            deterministic,
            num_rotate_args=1,
            **kw,
        )
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        err = _err(ref, out, f"{name}: token={token}")
        assert err <= _ERR_MAX, f"{name}, token={token}: mismatch ratio {err:.3%}"
        ret[f"{name} err"] = err
    return ret


test_fused_moe_mxfp4.__test__ = False


# ---------------------------------------------------------------------------
# FP8 weights on gfx942
# ---------------------------------------------------------------------------

SUPPORTED_GFX_FP8 = ["gfx942"]

_SKIP_FP8 = pytest.mark.skipif(
    get_gfx_runtime() not in SUPPORTED_GFX_FP8,
    reason="fused_moe(deterministic=True) with FP8 weights requires gfx942",
)

# QuantType names as vLLM passes them.
_FP8_QUANTS = ("per_128x128", "per_Token")
# model_dim, inter_dim, experts, topk of North Mini Code's routed experts.
_FP8_SHAPE = (2048, 768, 128, 8)
# Token counts on both sides of where the default changes its pipeline for
# these weights: split-K in stage 1 up to 4 tokens (block scales, no limit),
# the one-stage asm kernels from 17 (PTPC) and 33 (block scales), and with a
# limit the FlyDSL rows at 1, 17 to 32 and from 513, plus the power-of-two
# buckets of the tuned tables. They are also on both sides of where the mode
# changes its tile at this shape (160 and 512 tokens) and of the 128 and 256
# tokens a schedule by powers of two would use. Every check slices the one
# batch of _M tokens, so row r holds the same token and routing at every size.
_FP8_PREFIXES = (1, 2, 3, 4, 8, 16, 17, 32, 33, 64, 65, 128, 129, 160, 161, 256)
_FP8_PREFIXES += (257, 512, 513, 1024, 1025, 2048, 2049)
_FP8_ALONE = (0, 1, 31, 1000, 2303)
# Rows _fp8_stress_rows rewrites, and that the tile comparison runs alone too.
_FP8_STRESS = tuple(range(40, 50)) + (60, 61, 62, 63)
# Rows graded against the float64 reference.
_FP8_REF_ROWS = 256
# Largest relative L2 error of a token's row. FP8 activations and the bf16
# output put the deterministic path at 0.25% to 0.55% on MI300X.
_FP8_ROW_ERR_MAX = 1e-2
# Largest error of one element, relative to the RMS of its row. The row error
# alone lets one element of a 2048-wide row be off by 45% of the row RMS; the
# deterministic path stays below 0.025 on MI300X.
_FP8_ELEM_ERR_MAX = 5e-2

_CUDA = torch.device("cuda")


def _fp8_is_block(quant):
    return quant in ("per_128x128", "per_1x128")


def _fp8_q_type(quant):
    return QuantType.per_1x128 if _fp8_is_block(quant) else QuantType.per_Token


def _fp8_quant_blockscale_weight(w):
    """FP8 weights with one fp32 scale per 128x128 block, [E, N/128, K/128]."""
    e, n, k = w.shape
    blocks = w.view(e, n // 128, 128, k // 128, 128).permute(0, 1, 3, 2, 4)
    q, scale = aiter.pertoken_quant(
        blocks.contiguous().view(e, -1, 128 * 128), quant_dtype=dtypes.fp8
    )
    q = q.view(e, n // 128, k // 128, 128, 128).permute(0, 1, 3, 2, 4)
    return q.contiguous().view_as(w), scale.view(e, n // 128, k // 128)


_fp8_problems = {}


def _fp8_problem(quant, model_dim, inter_dim, E, topk):
    """Random weights of the layer in the layout vLLM hands over (FP8,
    preshuffled, separated gate and up rows) and _M tokens with their routing."""
    key = (quant, model_dim, inter_dim, E, topk)
    if key in _fp8_problems:
        return _fp8_problems[key]
    torch.manual_seed(0)
    torch.cuda.manual_seed(0)
    # Gate/up pre-activations of std ~8 put many of them past the limits tested.
    kw = {"dtype": dtypes.bf16, "device": _CUDA}
    dense = {
        "w1": torch.randn((E, 2 * inter_dim, model_dim), **kw) * (8.0 / model_dim**0.5),
        "w2": torch.randn((E, model_dim, inter_dim), **kw) / inter_dim**0.5,
    }
    p = {"quant": quant, "shape": (model_dim, inter_dim, E, topk), "ref": {}}
    for name, value in dense.items():
        if _fp8_is_block(quant):
            q, scale = _fp8_quant_blockscale_weight(value)
        else:
            # One scale per output channel of an expert.
            q, scale = aiter.pertoken_quant(value, quant_dtype=dtypes.fp8)
        p[f"{name}_qt"] = q
        p[name] = shuffle_weight(q, layout=(16, 16))
        p[f"{name}_scale"] = scale
    x = torch.randn((_M, model_dim), **kw)
    router = torch.randn((_M, E), **kw)
    p["x"] = x
    p["weights"], p["ids"] = fused_topk(x, router, topk, True)
    _fp8_problems[key] = p
    return p


def _fp8_dequant(p, name, e):
    """What the kernels multiply with for expert e, exactly: [N, K] in float64
    on the host. Made for one expert at a time and dropped after use: float64
    copies of every expert's weights are 4.8 GB for each scheme at the North
    Mini Code shape."""
    scale = p[f"{name}_scale"][e]
    if _fp8_is_block(p["quant"]):
        scale = scale.repeat_interleave(128, 0).repeat_interleave(128, 1)
    return (p[f"{name}_qt"][e].double() * scale.double()).cpu()


def _fp8_rows(p, rows):
    """A copy of the problem restricted to some tokens, for a test to change."""
    q = dict(p)
    for name in ("x", "weights", "ids"):
        q[name] = p[name][rows].clone()
    q["ref"] = {}
    return q


def _fp8_run(
    p, rows, deterministic, swiglu_limit=0.0, activation=ActivationType.Silu, **kw
):
    """fused_moe as vLLM's AITER FP8 experts call it: it allocates the output,
    the routing weights are applied in the Down, and an unset limit arrives as
    0.0."""
    return fused_moe(
        p["x"][rows],
        kw.pop("w1", p["w1"]),
        kw.pop("w2", p["w2"]),
        p["weights"][rows],
        p["ids"][rows],
        w1_scale=p["w1_scale"],
        w2_scale=p["w2_scale"],
        quant_type=getattr(QuantType, p["quant"]),
        activation=activation,
        swiglu_limit=swiglu_limit,
        deterministic=deterministic,
        **kw,
    )


def _fp8_bits(out):
    return out.contiguous().view(torch.int16)


def _fp8_same_bits(a, b):
    return a.shape == b.shape and torch.equal(_fp8_bits(a), _fp8_bits(b))


def _fp8_hip_requant(v, block):
    """[rows, n] float64 values, each bf16-representable, through the FP8
    activation quantizer the pipelines launch (one scale per 128 elements of a
    row for block scales, else one per row), returned dequantized."""
    quant = aiter.get_hip_quant(QuantType.per_1x128 if block else QuantType.per_Token)
    bf16 = v.to(dtypes.bf16)
    assert torch.equal(bf16.double(), v), "the activation quantizer reads bf16"
    q, scale = quant(bf16.to(_CUDA), quant_dtype=dtypes.fp8)
    groups = scale.numel() // v.shape[0]
    q = q.double().view(v.shape[0], groups, -1)
    return (q * scale.double().view(v.shape[0], groups, 1)).view_as(v).cpu()


def _fp8_run_torch(p, x, weights, ids, activation, swiglu_limit, clamp_first=True):
    """float64 CPU reference of the layer of problem p for tokens x [T, D] with
    routing weights and ids [T, topk]; routes with id -1 are dropped. The
    weights are p's, dequantized one expert at a time: w1 [2*I, D] (gate
    rows, then up rows) and w2 [D, I].

    The two GEMMs, the clamp, the activation and the routing sum are exact,
    and the activations are quantized where aiter's own FP8 quantizer puts
    them (the kernels read its output, so a reference with another
    tie-breaking would grade the quantizer and not the MoE).

    The clamp bounds the gate from above and the up projection on both sides
    before the activation, as the vLLM Triton path does. clamp_first=False is
    the other order for SiLU, clamp(SiLU(gate)), which the kernels must not
    match. The Gate/Up output is rounded to bf16 before the Down quantizes it,
    as the pipeline stores it.
    """
    tokens, topk = ids.shape
    model_dim, inter_dim = p["shape"][:2]
    block = _fp8_is_block(p["quant"])
    if activation == ActivationType.Swiglu:
        limit = SWIGLU_DEFAULT_LIMIT if not swiglu_limit else float(swiglu_limit)
        limit = None if math.isinf(limit) else limit
    else:
        limit = normalize_swiglu_limit(swiglu_limit)

    a1 = _fp8_hip_requant(x, block)
    act = torch.zeros((tokens, topk, inter_dim), dtype=torch.float64, device="cpu")
    routes = [
        (e, *(ids == e).nonzero(as_tuple=True)) for e in ids.unique().tolist() if e >= 0
    ]
    for e, t, k in routes:
        gate, up = (a1[t] @ _fp8_dequant(p, "w1", e).t()).chunk(2, dim=-1)
        if limit is not None:
            up = up.clamp(-limit, limit)
            if clamp_first:
                gate = gate.clamp(max=limit)
        if activation == ActivationType.Swiglu:
            act[t, k] = gate * torch.sigmoid(1.702 * gate) * (up + 1)
        else:
            gate = torch.nn.functional.silu(gate)
            if limit is not None and not clamp_first:
                gate = gate.clamp(max=limit)
            act[t, k] = gate * up
    act = act.to(dtypes.bf16).double()
    a2 = _fp8_hip_requant(act.view(tokens * topk, inter_dim), block).view_as(act)
    out = torch.zeros((tokens, model_dim), dtype=torch.float64, device="cpu")
    for e, t, k in routes:
        w2 = _fp8_dequant(p, "w2", e)
        out.index_add_(0, t, weights[t, k, None] * (a2[t, k] @ w2.t()))
    return out


def _fp8_reference(
    p, rows=_FP8_REF_ROWS, swiglu_limit=0.0, activation=ActivationType.Silu, **kw
):
    """The first `rows` rows of the float64 reference. Every row depends on its
    own token only, so they are computed once for each limit."""
    rows = min(rows, p["x"].shape[0])
    key = (rows, swiglu_limit, activation, *sorted(kw.items()))
    if key not in p["ref"]:
        p["ref"][key] = _fp8_run_torch(
            p,
            p["x"][:rows].double().cpu(),
            p["weights"][:rows].double().cpu(),
            p["ids"][:rows].long().cpu(),
            activation,
            swiglu_limit,
            **kw,
        )
    return p["ref"][key]


def _fp8_errors(ref, out):
    """Over the rows both have: the largest relative L2 error of a token's row,
    and the largest error of one element relative to the RMS of its row. A NaN
    or unwritten row scores inf."""
    rows = min(ref.shape[0], out.shape[0])
    ref = ref[:rows]
    diff = out[:rows].double().cpu() - ref
    norm = ref.norm(dim=1).clamp_min(1e-30)
    row = diff.norm(dim=1) / norm
    elem = diff.abs().amax(dim=1) / (norm / ref.shape[1] ** 0.5)
    return tuple(float(e.nan_to_num(float("inf")).max()) for e in (row, elem))


def _fp8_row_err(ref, out):
    return _fp8_errors(ref, out)[0]


def _fp8_check_close(ref, out, what="deterministic"):
    """Both error bounds of the deterministic path; returns the row error."""
    row, elem = _fp8_errors(ref, out)
    assert (
        row <= _FP8_ROW_ERR_MAX
    ), f"{what}: row error vs the float64 reference {row:.3%}"
    assert (
        elem <= _FP8_ELEM_ERR_MAX
    ), f"{what}: largest element error {elem:.4f} of its row's RMS"
    return row


def _fp8_check_repeatable(p, rows, out, deterministic, calls=3, **kw):
    """`out` is the result of the tokens `rows`: the same call gives its bits
    again."""
    for _ in range(calls):
        assert _fp8_same_bits(
            _fp8_run(p, rows, deterministic, **kw), out
        ), "differs from call to call"


def _fp8_check_alone_matches_batch(p, out, deterministic, alone=_FP8_ALONE, **kw):
    """`out` is the result of a batch of the first tokens: each token of
    `alone`, run alone, has the bits it has in that batch."""
    for r in alone:
        assert _fp8_same_bits(
            _fp8_run(p, slice(r, r + 1), deterministic, **kw), out[r : r + 1]
        ), f"token {r} alone differs from the same token in the batch"


def _fp8_check_batch_invariant(p, out, **kw):
    """`out` is the mode's result of all _M tokens. The same call again, single
    tokens, every prefix and a shuffled part of the batch must give its bits."""
    _fp8_check_repeatable(p, slice(None), out, True, **kw)
    _fp8_check_alone_matches_batch(p, out, True, **kw)
    for k in _FP8_PREFIXES:
        assert _fp8_same_bits(
            _fp8_run(p, slice(0, k), True, **kw), out[:k]
        ), f"first {k} tokens differ from the same tokens in the full batch"
    order = torch.randperm(_M, generator=torch.Generator().manual_seed(0))[:777]
    order = order.to(_CUDA)
    assert _fp8_same_bits(
        _fp8_run(p, order, True, **kw), out[order]
    ), "tokens in another order and batch differ from the same tokens"


def _fp8_launched_kernels(fn):
    """The result of one call and the names of the GPU kernels the profiler
    saw it launch, in launch order, without the ".kd" suffix some stacks give
    them."""
    with tpf.profile(
        activities=[tpf.ProfilerActivity.CPU, tpf.ProfilerActivity.CUDA]
    ) as prof:
        result = fn()
        torch.cuda.synchronize()
    names = []
    for event in prof.events():
        if str(event.device_type).split(".")[-1] != "CUDA":
            continue
        name = event.name.removesuffix(".kd")
        if name.startswith("Mem") or name in names:
            continue
        names.append(name)
    return result, names


@_SKIP_FP8
@pytest.mark.parametrize("limit", [0.0, 7.0])
@pytest.mark.parametrize("quant", _FP8_QUANTS)
def test_fp8_deterministic_batch_invariant(quant, limit):
    """SiLU without a clamp (0.0, as vLLM sends an unset limit) and with one:
    close to the reference, and every token has the same bits alone, in every
    prefix across the dispatch thresholds and from call to call."""
    p = _fp8_problem(quant, *_FP8_SHAPE)
    kw = {"swiglu_limit": limit}
    out = _fp8_run(p, slice(None), True, **kw)
    assert out.dtype == dtypes.bf16 and out.shape == (_M, _FP8_SHAPE[0])
    assert not out.isnan().any().item(), "deterministic output contains NaN"
    err = _fp8_check_close(_fp8_reference(p, **kw), out)
    if limit:
        # The clamp is applied: without it the result is far from this output.
        unclamped = _fp8_row_err(_fp8_reference(p, swiglu_limit=0.0), out)
        assert unclamped > 4 * err, f"clamp {limit} not applied ({unclamped:.3%})"
    _fp8_check_batch_invariant(p, out, **kw)


def _fp8_stand_in(value):
    """A stand-in for fused_moe: the hidden states with their first column set
    to value(tokens, call), the batch's token count and the number of calls
    before this one, which may be a tensor with one entry a token."""
    calls = itertools.count()

    def moe(hidden_states, *args, **kwargs):
        out = hidden_states.clone()
        out[:, 0] = value(out.shape[0], next(calls))
        return out

    return moe


@_SKIP_FP8
def test_fp8_checks_fail_on_one_dependence(monkeypatch):
    """Negative controls of the batch-invariance check that run no MoE kernel
    and read no tuned table: fused_moe is replaced by a stand-in whose result
    depends on one thing besides the token, and the part of the check for
    that thing fails while the parts before it pass."""
    p = dict.fromkeys(("w1", "w2", "w1_scale", "w2_scale"))
    p["quant"] = "per_Token"
    p["x"] = torch.randn((_M, 8), dtype=dtypes.bf16, device=_CUDA)
    p["weights"] = p["ids"] = torch.zeros((_M, 1), device=_CUDA)
    everything = slice(None)

    def run(value):
        monkeypatch.setattr(sys.modules[__name__], "fused_moe", _fp8_stand_in(value))
        return _fp8_run(p, everything, True)

    # On nothing but the token: every part passes.
    _fp8_check_batch_invariant(p, run(lambda tokens, call: 0))

    # On the call.
    out = run(lambda tokens, call: call)
    with pytest.raises(AssertionError, match="differs from call to call"):
        _fp8_check_repeatable(p, everything, out, True)
    with pytest.raises(AssertionError, match="differs from call to call"):
        _fp8_check_batch_invariant(p, run(lambda tokens, call: call))

    # On the token count of the batch.
    out = run(lambda tokens, call: tokens)
    _fp8_check_repeatable(p, everything, out, True)
    with pytest.raises(AssertionError, match="alone differs from the same token"):
        _fp8_check_alone_matches_batch(p, out, True)
    with pytest.raises(AssertionError, match="alone differs from the same token"):
        _fp8_check_batch_invariant(p, out)

    # On the token count, except for a token alone and the full batch.
    out = run(lambda tokens, call: tokens if 1 < tokens < _M else 0)
    _fp8_check_repeatable(p, everything, out, True)
    _fp8_check_alone_matches_batch(p, out, True)
    with pytest.raises(AssertionError, match="first 2 tokens differ"):
        _fp8_check_batch_invariant(p, out)

    # On a token's place in the batch, in a batch no prefix check has.
    def place(tokens, call):
        return torch.arange(tokens, device=_CUDA) if tokens == 777 else 0

    with pytest.raises(AssertionError, match="tokens in another order"):
        _fp8_check_batch_invariant(p, run(place))


@pytest.fixture
def fp8_no_tuned_rows(monkeypatch):
    """The default finds no tuned row and runs what its heuristics choose for
    the shape, so a test of the default does not change with the tuned
    tables. On the legacy code, whose tables these are."""
    empty = ({}, {})

    class NoTable(dict):
        def get(self, key, default=None):
            return empty

    monkeypatch.delenv("AITER_ONLINE_TUNE", raising=False)
    monkeypatch.setattr(fused_moe_module, "cfg_2stages", empty)
    monkeypatch.setattr(fused_moe_module, "cfg_2stages_by_limit_tag", NoTable())
    monkeypatch.setattr(fused_moe_module, "cfg_2stages_stage2_fp8", empty)
    fused_moe_module.get_2stage_cfgs.cache_clear()
    with moev2_hooks.legacy_only():
        yield
    # Before monkeypatch puts the tables back.
    fused_moe_module.get_2stage_cfgs.cache_clear()


@_SKIP_FP8
@pytest.mark.parametrize("quant", _FP8_QUANTS)
def test_fp8_default_depends_on_batch(quant, fp8_no_tuned_rows):
    """The default (deterministic=False) fails the parts of the
    batch-invariance check, each on its own, where the mode passes them. The
    default runs without tuned rows (fp8_no_tuned_rows), so what it launches
    follows from its heuristics and not from the tuned tables.

    At top-k 8 the default adds a token's routes with atomic adds, and no call
    repeats another: the repeat check fails, and so would any comparison of a
    token alone with the same token in a batch, whatever the batch does to it.

    At top-k 1 with the limit unset, the default repeats itself exactly both
    for a token alone and for a batch of 32 tokens (20 calls of 20 on MI300X),
    so no race is involved there. The mode passes the comparison of the two.
    With per_Token scales the default fails it on batch dependence alone: the
    CK two-stage kernels run the token alone, a one-stage asm kernel the batch.
    With block scales CK runs both, with other K split counts, and may give
    equal bits, so nothing is expected of the default there. A larger batch
    does not help: at 64 tokens the asm kernel runs it and no call repeats
    another (0 of 20 on MI325X)."""
    p = _fp8_problem(quant, *_FP8_SHAPE)
    with pytest.raises(AssertionError, match="differs from call to call"):
        _fp8_check_repeatable(p, slice(None), _fp8_run(p, slice(None), False), False)

    p = _fp8_problem(quant, *_FP8_SHAPE[:3], 1)
    batch, alone = slice(0, 32), (0, 1, 7, 31)
    for deterministic in (True, False):
        out = _fp8_run(p, batch, deterministic)
        _fp8_check_repeatable(p, batch, out, deterministic, calls=5)
        for r in alone:
            row = slice(r, r + 1)
            first = _fp8_run(p, row, deterministic)
            _fp8_check_repeatable(p, row, first, deterministic, calls=5)
        if deterministic:
            _fp8_check_alone_matches_batch(p, out, True, alone)
        elif not _fp8_is_block(quant):
            with pytest.raises(
                AssertionError, match="alone differs from the same token"
            ):
                _fp8_check_alone_matches_batch(p, out, False, alone)


@_SKIP_FP8
@pytest.mark.parametrize("quant", _FP8_QUANTS)
def test_fp8_deterministic_clamp_before_silu(quant):
    """The limit clamps the gate and the up projection before SiLU, the order of
    the vLLM Triton path. At a limit of 1 the other order, clamp(SiLU(gate)),
    and no clamp are both far from the output. None, 0 and inf do not clamp,
    with the same bits."""
    p = _fp8_problem(quant, *_FP8_SHAPE)
    rows = slice(0, _FP8_REF_ROWS)
    out = _fp8_run(p, rows, True, swiglu_limit=1.0)
    err = _fp8_check_close(_fp8_reference(p, swiglu_limit=1.0), out)
    other_order = _fp8_row_err(
        _fp8_reference(p, swiglu_limit=1.0, clamp_first=False), out
    )
    unclamped = _fp8_row_err(_fp8_reference(p, swiglu_limit=0.0), out)
    assert other_order > 10 * err, f"matches SiLU-then-clamp too ({other_order:.3%})"
    assert unclamped > 10 * err, f"clamp 1 not applied ({unclamped:.3%})"

    unset = _fp8_run(p, rows, True, swiglu_limit=0.0)
    for sentinel in (None, math.inf):
        assert _fp8_same_bits(
            _fp8_run(p, rows, True, swiglu_limit=sentinel), unset
        ), f"swiglu_limit={sentinel} differs from 0.0"
    assert not _fp8_same_bits(out, unset), "a limit of 1 changed nothing"


@_SKIP_FP8
@pytest.mark.parametrize("quant", _FP8_QUANTS)
def test_fp8_deterministic_swiglu(quant):
    """SwiGLU experts, with the limit left at None: it clamps at 7, SwiGLU's
    default. A limit of 3 clamps at 3: close to the reference at that limit,
    far from the one at the default, and a token alone has its bits."""
    p = _fp8_problem(quant, *_FP8_SHAPE)
    kw = {"swiglu_limit": None, "activation": ActivationType.Swiglu}
    out = _fp8_run(p, slice(None), True, **kw)
    _fp8_check_close(_fp8_reference(p, **kw), out)
    _fp8_check_batch_invariant(p, out, **kw)

    rows = slice(0, _FP8_REF_ROWS)
    at_3 = dict(kw, swiglu_limit=3.0)
    out = _fp8_run(p, rows, True, **at_3)
    err = _fp8_check_close(_fp8_reference(p, **at_3), out, "SwiGLU, limit 3")
    default = _fp8_row_err(_fp8_reference(p, **kw), out)
    assert default > 10 * err, f"limit 3 not applied ({default:.3%})"
    _fp8_check_alone_matches_batch(p, out, True, alone=(0, 1, 31), **at_3)


def _fp8_stress_rows(p):
    """Rewrite the rows _FP8_STRESS of a problem to what the activation
    quantizers and the routing sum round differently if anything does: zero,
    one nonzero element, tiny and large magnitudes, constants, alternating
    signs, an outlier, half a row of zeros, and routes with zero weight or no
    expert.
    """
    x, weights, ids = p["x"], p["weights"], p["ids"]
    model_dim, topk = x.shape[1], ids.shape[1]
    r = _FP8_STRESS[0]
    x[r] = 0
    x[r + 1] = 0
    x[r + 1, 5] = 1.0
    x[r + 2] *= 1e-6
    x[r + 3] *= 1e-20
    x[r + 4] *= 32.0
    x[r + 5] = 1.0
    x[r + 6] = -1.0
    x[r + 7, 100] = 300.0
    x[r + 8] = torch.where(torch.arange(model_dim, device=_CUDA) % 2 == 0, 0.5, -0.5)
    x[r + 9, : model_dim // 2] = 0
    weights[60, 1:] = 0
    ids[61, 1:] = -1
    weights[62] = 1.0 / topk
    weights[63] = 0


def _fp8_run_on_tile(monkeypatch, block_m):
    """Make the mode try one tile height only, whatever the token count, and
    return the list that receives the config of every call from then on. Only
    the legacy code records it: the calls run in `moev2_hooks.legacy_only`."""
    ran = []
    metadata = fused_moe_module._deterministic_fp8_metadata

    def recorded(*args):
        result = metadata(*args)
        ran.append(result.full_impl.config)
        return result

    monkeypatch.setattr(
        deterministic_module, "_deterministic_fp8_tile_order", lambda *args: (block_m,)
    )
    monkeypatch.setattr(fused_moe_module, "_deterministic_fp8_metadata", recorded)
    return ran


@_SKIP_FP8
@pytest.mark.parametrize(
    "quant,model_dim,inter_dim,E,topk,tiles",
    [
        # North Mini Code: all three tiles.
        ("per_128x128", 2048, 768, 128, 8, (16, 32, 64)),
        ("per_Token", 2048, 768, 128, 8, (16, 32, 64)),
        # Its intermediate width per GPU at TP2 is not a multiple of 256: no
        # 16-row tile.
        ("per_128x128", 2048, 384, 128, 8, (32, 64)),
        # A wide intermediate does not fit the 64-row tile.
        ("per_Token", 2048, 1536, 16, 4, (16, 32)),
    ],
)
def test_fp8_deterministic_tiles_same_bits(
    quant, model_dim, inter_dim, E, topk, tiles, monkeypatch
):
    """The token count chooses the tile, so batch invariance rests on this: the
    same token has the same bits on every tile that runs its shape, in the full
    batch, in batches of every size around the tile heights and the schedule's
    bounds, alone, and in another order; rows of extreme values included. The
    result is close to the reference."""
    shape = (model_dim, inter_dim, E, topk)
    assert tuple(
        deterministic_module._deterministic_fp8_tiles(*shape, _fp8_q_type(quant))
    ) == (tiles), "the tiles that run this shape changed"
    p = _fp8_rows(_fp8_problem(quant, *shape), slice(None))
    _fp8_stress_rows(p)
    kw = {"swiglu_limit": 7.0}
    # The tile the schedule picks for the whole batch.
    out = _fp8_run(p, slice(None), True, **kw)
    _fp8_check_close(_fp8_reference(p, **kw), out)
    batches = (1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 160, 161)
    batches += (255, 256, 257, 512, 513, 1025)
    order = torch.randperm(_M, generator=torch.Generator().manual_seed(1))[:777]
    order = order.to(_CUDA)
    for block_m in tiles:
        with monkeypatch.context() as patch, moev2_hooks.legacy_only():
            ran = _fp8_run_on_tile(patch, block_m)
            assert _fp8_same_bits(
                _fp8_run(p, slice(None), True, **kw), out
            ), f"the {block_m}-row tile differs on the full batch"
            for k in batches:
                assert _fp8_same_bits(
                    _fp8_run(p, slice(0, k), True, **kw), out[:k]
                ), f"the {block_m}-row tile differs on the first {k} tokens"
            for r in _FP8_ALONE + _FP8_STRESS:
                assert _fp8_same_bits(
                    _fp8_run(p, slice(r, r + 1), True, **kw), out[r : r + 1]
                ), f"the {block_m}-row tile differs on token {r} alone"
            assert _fp8_same_bits(
                _fp8_run(p, order, True, **kw), out[order]
            ), f"the {block_m}-row tile differs on a shuffled part of the batch"
        nk = 256 if block_m == 16 else 128
        assert set(ran) == {f"{block_m}_{nk}_{nk}_True:default:0"}, set(ran)


@_SKIP_FP8
def test_fp8_deterministic_tile_schedule():
    """The tile at each token count, and its fallback where a tile does not run
    the shape."""
    # North Mini Code: 16 rows while an expert has at most 10 routes on average
    # (160 tokens), 32 rows up to 4096 routes (512 tokens), then 64.
    nmc = {1: 16, 128: 16, 160: 16, 161: 32, 256: 32, 512: 32, 513: 64, 16400: 64}
    schedule = (
        ("per_128x128", (2048, 768, 128, 8), nmc),
        ("per_Token", (2048, 768, 128, 8), nmc),
        # Its widths under tensor parallelism have no 16-row tile (they are not
        # a multiple of 256): the next tile that runs the shape takes over.
        ("per_128x128", (2048, 384, 128, 8), {1: 32, 160: 32, 512: 32, 513: 64}),
        ("per_Token", (2048, 192, 128, 8), {1: 64, 161: 64, 8192: 64}),
        # Fewer experts and routes: the bounds follow the routes, not the tokens.
        ("per_Token", (2048, 768, 32, 8), {40: 16, 41: 32, 512: 32, 513: 64}),
        ("per_Token", (2048, 768, 128, 4), {320: 16, 321: 32, 1024: 32, 1025: 64}),
        # No 64-row tile: large batches stay on the 32-row one.
        ("per_128x128", (2048, 1536, 16, 4), {1: 16, 40: 16, 41: 32, 8192: 32}),
        # The 16-row tile alone.
        ("per_Token", (1024, 2304, 8, 2), {1: 16, 41: 16, 8192: 16}),
    )
    for quant, shape, expected in schedule:
        for tokens, block_m in expected.items():
            where = f"{quant} {shape}, {tokens} tokens"
            config = deterministic_module._deterministic_fp8_config(
                tokens, *shape, _fp8_q_type(quant)
            )
            assert (
                config is not None and int(config.split("_")[0]) == block_m
            ), f"{where}: {config}, expected the {block_m}-row tile"
            metadata = fused_moe_module._deterministic_fp8_metadata(
                tokens, *shape, _fp8_q_type(quant)
            )
            assert metadata.block_m == block_m, where
            assert metadata.full_impl.config == config, where


@_SKIP_FP8
@pytest.mark.parametrize(
    "quant,model_dim,inter_dim,E,topk,tiles",
    [
        # North Mini Code's intermediate width per GPU at TP4: the 64-row tile
        # at every token count.
        ("per_Token", 2048, 192, 128, 8, (64,)),
        # Only the 16-row tile is wide enough; with block scales its Gate/Up
        # quantizes its own output for the Down.
        ("per_128x128", 1024, 2304, 8, 2, (16,)),
    ],
)
def test_fp8_deterministic_single_tile_shapes(
    quant, model_dim, inter_dim, E, topk, tiles
):
    """Shapes that one tile runs at every token count: every token has the same
    bits alone and in every prefix, and stays close to the reference."""
    p = _fp8_problem(quant, model_dim, inter_dim, E, topk)
    assert tuple(
        deterministic_module._deterministic_fp8_tiles(
            model_dim, inter_dim, E, topk, _fp8_q_type(quant)
        )
    ) == (tiles)
    kw = {"swiglu_limit": 7.0}
    out = _fp8_run(p, slice(None), True, **kw)
    _fp8_check_close(_fp8_reference(p, **kw), out)
    _fp8_check_batch_invariant(p, out, **kw)


@_SKIP_FP8
@pytest.mark.parametrize("quant", _FP8_QUANTS)
def test_fp8_deterministic_large_batch(quant):
    """16,400 tokens (past the largest tuned bucket), each with the bits it has
    in the _M-token batch; no tokens give an empty result."""
    p = _fp8_problem(quant, *_FP8_SHAPE)
    kw = {"swiglu_limit": 7.0}
    out = _fp8_run(p, slice(None), True, **kw)
    rows = torch.arange(16400, device=_CUDA) % _M
    assert _fp8_same_bits(_fp8_run(p, rows, True, **kw), out[rows])
    empty = _fp8_run(p, slice(0, 0), True, **kw)
    assert empty.shape == (0, _FP8_SHAPE[0]) and empty.dtype == dtypes.bf16


@_SKIP_FP8
def test_fp8_deterministic_skewed_routing():
    """Every token routed to the same 8 of the 128 experts, so each of them
    has as many routes as the batch has tokens and fills many tiles, while
    the tile follows the average over all experts: close to the reference,
    and every token has the same bits alone, in every prefix and in another
    order."""
    p = _fp8_rows(_fp8_problem("per_128x128", *_FP8_SHAPE), slice(None))
    topk = _FP8_SHAPE[3]
    p["ids"][:] = torch.arange(3, 3 + topk, device=_CUDA, dtype=p["ids"].dtype)
    kw = {"swiglu_limit": 7.0}
    out = _fp8_run(p, slice(None), True, **kw)
    _fp8_check_close(_fp8_reference(p, **kw), out, "skewed routing")
    _fp8_check_batch_invariant(p, out, **kw)


@_SKIP_FP8
@pytest.mark.parametrize("quant", _FP8_QUANTS)
def test_fp8_deterministic_zero_routing_weights(quant):
    """Routes with zero weight do not change a token's result: half the tokens
    keep only their first route. Dropped routes (topk_ids -1) give the same
    bits as zero-weight ones."""
    M = 300
    p = _fp8_rows(_fp8_problem(quant, *_FP8_SHAPE), slice(0, M))
    p["weights"][::2, 1:] = 0
    kw = {"swiglu_limit": 7.0}
    out = _fp8_run(p, slice(None), True, **kw)
    _fp8_check_close(_fp8_reference(p, **kw), out, "zero routing weights")
    for i in range(4):
        alone = _fp8_run(p, slice(i, i + 1), True, **kw)
        assert _fp8_same_bits(alone, out[i : i + 1]), f"token {i} alone differs"
    p["ids"][::2, 1:] = -1
    for _ in range(2):
        assert _fp8_same_bits(
            _fp8_run(p, slice(None), True, **kw), out
        ), "dropped routes differ from zero-weight routes"


@_SKIP_FP8
@pytest.mark.parametrize("quant", _FP8_QUANTS)
def test_fp8_deterministic_call_variants(quant):
    """Ways to make the same call give the same bits: num_local_tokens below the
    batch capacity, a caller's output buffer (NaN-filled, so an unwritten
    element shows), the FP8 activation dtype named, and the weight scales
    without their trailing axis or flat per expert (they are read by position,
    [E, 2*I] channels for PTPC or [E, N/128, K/128] blocks)."""
    p = _fp8_problem(quant, *_FP8_SHAPE)
    E = _FP8_SHAPE[2]
    kw = {"swiglu_limit": 7.0}
    rows = slice(0, 300)
    out = _fp8_run(p, rows, True, **kw)

    local = 129
    n_local = torch.tensor([local], dtype=dtypes.i32, device=_CUDA)
    capacity = _fp8_run(p, rows, True, num_local_tokens=n_local, **kw)
    assert _fp8_same_bits(capacity[:local], out[:local]), "local tokens differ"

    buffer = torch.full_like(out, float("nan"))
    returned = _fp8_run(p, rows, True, output=buffer, **kw)
    assert returned is buffer and _fp8_same_bits(buffer, out)

    assert _fp8_same_bits(_fp8_run(p, rows, True, quant_dtype_a=dtypes.fp8, **kw), out)

    flat = dict(
        p,
        w1_scale=p["w1_scale"].reshape(E, -1),
        w2_scale=p["w2_scale"].reshape(E, -1),
    )
    assert flat["w1_scale"].shape != p["w1_scale"].shape
    assert _fp8_same_bits(_fp8_run(flat, rows, True, **kw), out)


@_SKIP_FP8
@pytest.mark.parametrize("quant", _FP8_QUANTS)
def test_fp8_deterministic_runs_one_pipeline(quant, monkeypatch):
    """The mode asks no tuned table and launches the same FlyDSL kernels at
    every token count, on each of its tiles: no CK kernel (the stage-2 tiles of
    #9633 among them) and no asm kernel (the stage-1 kernels of #9338 among
    them)."""
    p = _fp8_problem(quant, *_FP8_SHAPE)
    tiles = {1: 16, 160: 16, 161: 32, 512: 32, 513: 64, _M: 64}
    for token, block_m in tiles.items():
        metadata = fused_moe_module._deterministic_fp8_metadata(
            token, *_FP8_SHAPE, _fp8_q_type(quant)
        )
        assert metadata.stage1 is None and metadata.stage2 is None
        assert not metadata.run_1stage and metadata.ksplit == 0
        assert metadata.block_m == block_m
        nk = 256 if block_m == 16 else 128
        assert metadata.full_impl.config == f"{block_m}_{nk}_{nk}_True:default:0"

    out = _fp8_run(p, slice(None), True)

    def no_tuned_dispatch(*args, **kwargs):
        raise AssertionError("the tuned dispatch was consulted")

    monkeypatch.setattr(fused_moe_module, "get_2stage_cfgs", no_tuned_dispatch)
    # The default does consult it, so the patch bites (on the legacy code, which
    # reads it).
    with moev2_hooks.legacy_only(), pytest.raises(
        AssertionError, match="tuned dispatch"
    ):
        _fp8_run(p, slice(0, 8), False)

    # A profile can miss kernels of a call: the first profile of a process has
    # been seen without the call's first launches, and on torch 2.15 with ROCm
    # 10.2 some calls show no kernel or only Gate/Up. So no call may show a
    # kernel outside the pipeline, and each of its kernels must show in some
    # call. The first profile is not read.
    _fp8_launched_kernels(functools.partial(_fp8_run, p, slice(0, 1), True))
    expected = {
        "moe_2stage_gateup_prefill_1x4_0",
        "moe_2stage_down_prefill_1x4_0",
        "sorted_sum_kernel_0",
    }
    seen = set()
    for token in (1, 3, 16, 17, 33, 64, 160, 161, 257, 512, 513, 1024, _M):
        result, names = _fp8_launched_kernels(
            functools.partial(_fp8_run, p, slice(0, token), True)
        )
        assert _fp8_same_bits(result, out[:token])
        text = " ".join(names)
        assert "ck::" not in text and "fmoe_" not in text, names
        assert "moe_ck2stages" not in text and "blockscale" not in text.lower(), names
        # Sorting and the activation quantizer are shared with the default.
        shared = ("moe_sorting", "scaled_quant")
        pipeline = {n for n in names if not any(s in n for s in shared)}
        assert pipeline <= expected, f"{token} tokens: {names}"
        seen |= pipeline
    assert seen == expected, seen


@_SKIP_FP8
@pytest.mark.parametrize("quant", _FP8_QUANTS)
def test_fp8_default_does_not_reach_deterministic_code(quant, monkeypatch):
    """deterministic=False never enters the deterministic selection."""
    p = _fp8_problem(quant, *_FP8_SHAPE)

    def unreachable(*args, **kwargs):
        raise AssertionError("the deterministic selection ran with the mode off")

    for name in (
        "_check_deterministic_fp8_supported",
        "_check_deterministic_fp8_channel_scales",
        "_deterministic_fp8_metadata",
        "_deterministic_fp8_config",
        "_deterministic_fp8_tiles",
        "_deterministic_fp8_tile_order",
        "_deterministic_fp8_max_tokens",
        "_deterministic_fp8_unreadable_shuffle",
    ):
        monkeypatch.setattr(deterministic_module, name, unreachable)
    monkeypatch.setattr(fused_moe_module, "_deterministic_fp8_metadata", unreachable)
    for token, limit in itertools.product((1, 17, 64, 600), (0.0, 7.0)):
        out = _fp8_run(p, slice(0, token), False, swiglu_limit=limit)
        err = _fp8_row_err(_fp8_reference(p, swiglu_limit=limit), out)
        # The default's one-stage asm kernels reach 3.7% on MI300X.
        assert err <= 6e-2, f"default, {token} tokens, limit {limit}: {err:.3%}"
    with pytest.raises(AssertionError, match="mode off"):
        _fp8_run(p, slice(0, 8), True)


@_SKIP_FP8
def test_fp8_deterministic_rejects_unsupported(monkeypatch):
    """Calls the deterministic path cannot run raise instead of running a path
    whose results would depend on the batch, returning wrong rows, or reading a
    weight scale buffer past its end."""
    E, topk = 8, 2
    p = _fp8_rows(_fp8_problem("per_Token", 1024, 256, E, topk), slice(0, 8))

    def call(in_dtype=dtypes.bf16, quant="per_Token", w1_scale=None, **kw):
        q = dict(p, quant=quant, x=p["x"].to(in_dtype))
        if w1_scale is not None:
            q["w1_scale"] = w1_scale
        return _fp8_run(q, slice(None), True, **kw)

    def shuffled(**kw):
        return {name: shuffle_weight(p[f"{name}_qt"], **kw) for name in ("w1", "w2")}

    assert call().shape == (8, 1024)
    cases = (
        ("SiLU or SwiGLU only", {"activation": ActivationType.Gelu}),
        ("activation dtype", {"quant_dtype_a": dtypes.bf16}),
        ("stage-2 activation dtype", {"quant_dtype_a2": dtypes.bf16}),
        ("bf16 only", {"in_dtype": dtypes.fp16}),
        ("separated only", {"gate_mode": GateMode.INTERLEAVE.value}),
        ("not both preshuffled", {"w2": p["w2_qt"]}),
        # Shuffles the kernels cannot read: they would give wrong rows.
        (r"layout \(32, 16\) \(only shuffle_weight's", shuffled(layout=(32, 16))),
        (
            r"layout \(32, 16\)",
            {"w2": shuffle_weight(p["w2_qt"], layout=(32, 16))},
        ),
        (
            "gate and up rows interleaved",
            {"w1": shuffle_weight(p["w1_qt"], is_guinterleave=True, gate_up=True)},
        ),
        (
            r"layout \(16, 32\), is_guinterleave",
            shuffled(layout=(16, 32), is_guinterleave=True),
        ),
        ("doweight_stage1", {"doweight_stage1": True}),
        (
            "expert-parallel masking",
            {"expert_mask": torch.ones(E, dtype=dtypes.i32, device=_CUDA)},
        ),
        (
            "prequantized activations",
            {"a1_scale": torch.ones((8, 1), dtype=dtypes.fp32, device=_CUDA)},
        ),
        (
            "per-expert bias",
            {"bias2": torch.zeros((E, 1024), dtype=dtypes.fp32, device=_CUDA)},
        ),
        ("padding", {"hidden_pad": 128}),
        (r"output dtype torch.float16 \(bf16 only", {"dtype": dtypes.fp16}),
        (
            "prequantized activations",
            {"a2_scale": torch.ones((8 * topk, 1), dtype=dtypes.fp32, device=_CUDA)},
        ),
        (
            "per-expert bias",
            {"bias1": torch.zeros((E, 512), dtype=dtypes.fp32, device=_CUDA)},
        ),
        ("padding", {"intermediate_pad": 64}),
        (
            # Gate rows only.
            "non-g1u1 weights",
            {
                "w1": shuffle_weight(p["w1_qt"][:, :256].contiguous(), layout=(16, 16)),
                "w1_scale": p["w1_scale"][:, :256].contiguous(),
            },
        ),
        (
            "stage2_scatter",
            {
                "stage2_scatter": Stage2ScatterContext(
                    arena_handle=0,
                    combine_input_offset=0,
                    slot_stride_bytes=2048,
                    max_tokens_per_rank=8,
                    world_size=1,
                    source_token_map=torch.arange(8, dtype=dtypes.i32, device=_CUDA),
                )
            },
        ),
        # The token count picks the tile: any block_size_M is refused, also the
        # 16 rows that the mode itself runs 8 tokens of this shape on.
        (r"block_size_M=16 \(the token count picks", {"block_size_M": 16}),
        (r"block_size_M=32 \(the token count picks", {"block_size_M": 32}),
        (r"block_size_M=64 \(the token count picks", {"block_size_M": 64}),
    )
    assert deterministic_module._deterministic_fp8_config(
        8, 1024, 256, E, topk, QuantType.per_Token
    ).startswith("16_")
    for match, kw in cases:
        with pytest.raises(NotImplementedError, match=match):
            call(**kw)
    # -1 is fused_moe's own value for an unset block_size_M.
    assert _fp8_same_bits(call(block_size_M=-1), call())
    # The mode is one implementation of the whole MoE, with no stage 2 for a
    # staged call to take over: refused in the words of the default dispatch.
    with pytest.raises(
        NotImplementedError, match=r"a staged call \(separate stage 2\)"
    ):
        fused_moe_prepare_stage2(
            p["x"],
            p["w1"],
            p["w2"],
            p["weights"],
            p["ids"],
            w1_scale=p["w1_scale"],
            w2_scale=p["w2_scale"],
            quant_type=QuantType.per_Token,
            activation=ActivationType.Silu,
            deterministic=True,
        )
    # Shuffles with the bytes of layout (16, 16): the layout's second number
    # does not change them, nor does is_guinterleave without gate_up.
    for kw in ({"layout": (16, 32)}, {"is_guinterleave": True}):
        assert _fp8_same_bits(call(**shuffled(**kw)), call()), kw

    # The kernels read the PTPC scales by position, one fp32 scale per output
    # channel of an expert. A buffer too short for those reads, or of another
    # dtype, is refused for either weight before a kernel is launched on it; a
    # flat buffer of the full length is read as the quantizer's [E, N, 1].
    for name, channels in (("w1_scale", 2 * 256), ("w2_scale", 1024)):
        scale = p[name]
        assert scale.dtype == dtypes.fp32 and scale.numel() == E * channels
        reads = rf"reads {name} as {E * channels} float32 scales"
        for short in (scale.flatten()[:1].clone(), scale.flatten()[:-1].clone()):
            with pytest.raises(ValueError, match=rf"{reads}.*got {short.numel()} el"):
                _fp8_run(dict(p, **{name: short}), slice(None), True)
        with pytest.raises(TypeError, match=rf"{reads}.*got dtype torch.bfloat16"):
            _fp8_run(dict(p, **{name: scale.to(dtypes.bf16)}), slice(None), True)
        with pytest.raises(ValueError, match=rf"{reads}.*got None"):
            _fp8_run(dict(p, **{name: None}), slice(None), True)
        flat = _fp8_run(dict(p, **{name: scale.flatten()}), slice(None), True)
        assert _fp8_same_bits(flat, call()), name

    # One scale per tensor is not one of the two FP8 schemes: the message names
    # them, with or without an activation dtype, and no MXFP4 requirement.
    for kw in ({}, {"quant_dtype_a": dtypes.fp8}):
        with pytest.raises(NotImplementedError) as refused:
            call(quant="per_Tensor", **kw)
        message = str(refused.value)
        assert "QuantType.per_Tensor" in message, message
        assert "FP8 weights with QuantType.per_1x128 (per_128x128) or" in message
        assert "QuantType.per_Token on gfx942" in message, message
        for mxfp4_only in ("interleaved", "quant_dtype_a", "gfx=", "MXFP8"):
            assert mxfp4_only not in message, message

    # A hidden size the prefill tiles cannot split.
    q = _fp8_rows(_fp8_problem("per_Token", 1152, 256, E, topk), slice(0, 8))
    with pytest.raises(NotImplementedError, match="no tile of the gfx942"):
        _fp8_run(q, slice(None), True)

    # The largest batch of each tile: tile, hidden and intermediate size,
    # experts, top-k, scheme, tokens. Measured on MI300X: the mode has the bits
    # of the same tokens in small batches at these counts; one token more gives
    # wrong rows (where the 32-bit offsets of the Gate/Up output wrap, or its
    # input reaches 2^32 bytes) or a failed launch (past 65536 tile blocks).
    most = (
        # The Gate/Up output, bf16.
        (16, 1024, 2304, 8, 2, "per_Token", 466032),
        (32, 2048, 1536, 16, 4, "per_128x128", 349524),
        (64, 2048, 768, 128, 8, "per_Token", 349524),
        (16, 2048, 4096, 8, 8, "per_Token", 65534),
        # The Gate/Up output where it is FP8, one byte an element.
        (16, 1024, 8192, 8, 2, "per_128x128", 262142),
        # The tile blocks of a launch.
        (16, 1024, 2304, 8, 2, "per_128x128", 524225),
        (64, 1024, 256, 8, 2, "per_Token", 2096897),
        # The Gate/Up input, FP8: the same shape at a hidden size of 4096, a
        # hidden size that does not divide 2^32, and the 16-row tile.
        (64, 4096, 256, 8, 2, "per_Token", 1048575),
        (64, 4096, 256, 8, 2, "per_128x128", 1048575),
        (64, 3072, 256, 8, 2, "per_Token", 1398101),
        (16, 8192, 2304, 8, 1, "per_Token", 524287),
        (16, 8192, 2304, 8, 1, "per_128x128", 524287),
    )
    for block_m, model_dim, inter_dim, experts, routes, quant, tokens in most:
        assert (
            deterministic_module._deterministic_fp8_max_tokens(
                block_m, model_dim, inter_dim, experts, routes, _fp8_q_type(quant)
            )
            == tokens
        ), (block_m, model_dim, inter_dim, experts, routes, quant)
    # At the cap of a shape the rows are right: each token has the bits it has
    # in chunks of 8192 tokens. One token more is refused, before anything is
    # allocated for the call.
    wide = _fp8_problem("per_Token", 1024, 4096, 8, 8)
    cap = deterministic_module._deterministic_fp8_max_tokens(
        16, 1024, 4096, 8, 8, QuantType.per_Token
    )
    assert cap == 65534
    rows = torch.arange(cap + 1, device=_CUDA) % _M
    chunks = [
        _fp8_run(wide, rows[start : start + 8192], True)
        for start in range(0, cap, 8192)
    ]
    assert _fp8_same_bits(
        _fp8_run(wide, rows[:cap], True), torch.cat(chunks)[:cap]
    ), f"{cap} tokens differ from the same tokens in chunks of 8192"
    del chunks
    with pytest.raises(NotImplementedError, match=r"65535 tokens \(at most 65534"):
        _fp8_run(wide, rows, True)
    # The Gate/Up input is the limit where the hidden size is large against
    # top-k times the intermediate size. The call is refused before its
    # tokens are read, so they are left uninitialized.
    tall = dict(_fp8_problem("per_Token", 4096, 256, E, topk))
    tall["x"] = torch.empty((1048576, 4096), dtype=dtypes.bf16, device=_CUDA)
    tall["weights"] = torch.zeros((1048576, topk), device=_CUDA)
    tall["ids"] = torch.zeros((1048576, topk), dtype=dtypes.i32, device=_CUDA)
    with pytest.raises(
        NotImplementedError,
        match=r"1048576 tokens \(at most 1048575 at hidden size 4096 ",
    ):
        _fp8_run(tall, slice(None), True)
    del tall

    monkeypatch.setattr(fused_moe_module, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(deterministic_module, "get_gfx_runtime", lambda: "gfx950")
    with pytest.raises(NotImplementedError, match=r"FP8 weights on .* \(gfx942 only"):
        call()


# Replays of a captured call in one timed round, and rounds.
_FP8_REPLAYS = 20
_FP8_ROUNDS = 5


def _fp8_capture(fn):
    """One call of fn captured in a CUDA graph (after the calls that compile
    and cache its kernels), and the tensor each replay writes its result to."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    return graph, out


def _fp8_replay_us(graph):
    """Time of one replay of a captured call: _FP8_REPLAYS replays between two
    synchronizes, so the host waits for the device once."""
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(_FP8_REPLAYS):
        graph.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / _FP8_REPLAYS * 1e6


@benchmark()
def test_fused_moe_fp8(token, model_dim, inter_dim, E, topk, quant, swiglu_limit):
    """GPU time of the default and the deterministic path (SiLU), each graded
    against the float64 reference.

    `us` is the time of one replay of the call captured in a CUDA graph: what
    the GPU spends on the call's kernels, from the first launch to the last
    result, without the Python and launch time of the call, which a server
    that replays a graph does not pay either and which is most of a single
    call's wall time at small token counts. It is the median of _FP8_ROUNDS
    rounds of _FP8_REPLAYS replays; the two paths take turns, so that load on
    the host and the device meets both alike. `kernels us` is run_perftest's
    profiler time on the device, the kernels alone, without the gaps between
    them.
    """
    full = _fp8_problem(quant, model_dim, inter_dim, E, topk)
    p = _fp8_rows(full, torch.arange(token, device=_CUDA) % _M)
    ref = _fp8_reference(full, min(token, _FP8_REF_ROWS), swiglu_limit=swiglu_limit)
    candidates = {"default": False, "deterministic": True}

    # Gate/up and down projections; FP8 weights of the experts the tokens use,
    # bf16 activations in and out.
    flops = 2 * token * topk * 3 * model_dim * inter_dim
    used = p["ids"].unique().numel()
    nbytes = used * 3 * model_dim * inter_dim + 2 * (2 * token * model_dim)

    graphs = {
        name: _fp8_capture(
            functools.partial(_fp8_run, p, slice(None), deterministic, swiglu_limit)
        )
        for name, deterministic in candidates.items()
    }
    replay = {name: [] for name in candidates}
    for _ in range(_FP8_ROUNDS):
        for name, (graph, _) in graphs.items():
            replay[name].append(_fp8_replay_us(graph))

    ret = {"gfx": get_gfx_runtime()}
    for name, deterministic in candidates.items():
        # One copy of the arguments: rotating copies of every expert's weights
        # would not fit, and the weights exceed the caches anyway.
        out, kernels_us = run_perftest(
            _fp8_run,
            p,
            slice(None),
            deterministic,
            swiglu_limit,
            num_rotate_args=1,
        )
        us = statistics.median(replay[name])
        ret[f"{name} us"] = us
        ret[f"{name} kernels us"] = kernels_us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        replayed = graphs[name][1]
        if deterministic:
            assert _fp8_same_bits(
                replayed, out
            ), f"{name}, token={token}: replay differs"
        # Both the call and the replay of its graph are graded. The default's
        # one-stage asm kernels reach 3.7% on MI300X.
        err = max(_fp8_row_err(ref, out), _fp8_row_err(ref, replayed))
        bound = _FP8_ROW_ERR_MAX if deterministic else 6e-2
        assert err <= bound, f"{name}, token={token}: row error {err:.3%}"
        ret[f"{name} err"] = err
    return ret


test_fused_moe_fp8.__test__ = False


def main():
    gfx = get_gfx_runtime()
    if gfx not in SUPPORTED_GFX + SUPPORTED_GFX_FP8:
        aiter.logger.warning(
            "fused_moe(deterministic=True) unsupported on %s; skipping", gfx
        )
        return 0
    fp8 = gfx in SUPPORTED_GFX_FP8

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="fused_moe(deterministic=True) for MXFP4 MoE (gfx950) and FP8 "
        "MoE (gfx942): checks and latency",
    )
    parser.add_argument(
        "-t",
        "--token",
        type=int,
        nargs="*",
        default=(
            [1, 8, 128, 256, 1024, 8192] if fp8 else [1, 8, 32, 128, 256, 1024, 4096]
        ),
        help="""Tokens.
    e.g.: -t 1 256""",
    )
    parser.add_argument(
        "-s",
        "--shape",
        type=dtypes.str2tuple,
        nargs="*",
        default=[_FP8_SHAPE] if fp8 else [(3072, 3072, 128, 4), (6144, 1536, 129, 5)],
        help="""model_dim, inter_dim, experts, topk (gfx950: gpt-oss-120b; MiniMax-M3
    at TP2. gfx942: North Mini Code).
    e.g.: -s 3072,3072,128,4""",
    )
    parser.add_argument(
        "-q",
        "--quant",
        type=str,
        choices=_FP8_QUANTS,
        nargs="*",
        default=list(_FP8_QUANTS),
        help="""FP8 weight scheme (gfx942).
    e.g.: -q per_Token""",
    )
    parser.add_argument(
        "-l",
        "--limit",
        type=float,
        nargs="*",
        default=[0.0, 7.0],
        help="""swiglu_limit of the FP8 sweep (gfx942); 0 is unset, as vLLM sends it.
    e.g.: -l 0 7""",
    )
    parser.add_argument(
        "--bench",
        action="store_true",
        help="gfx942: after the checks, the GPU-time sweep of the default and the\n"
        "deterministic path with FP8 weights (not part of CI).",
    )
    args = parser.parse_args()

    aiter.logger.info("fused_moe deterministic: running correctness checks...")
    status = pytest.main([__file__, "-q", "-p", "no:cacheprovider"])
    if status != pytest.ExitCode.OK:
        aiter.logger.error(
            "fused_moe deterministic: checks failed (pytest exit %s); skipping perf sweep",
            int(status),
        )
        return 1

    if fp8:
        if not args.bench:
            return 0
        for quant in args.quant:
            df = []
            for (model_dim, inter_dim, E, topk), limit, token in itertools.product(
                args.shape, args.limit, args.token
            ):
                df.append(
                    test_fused_moe_fp8(
                        token, model_dim, inter_dim, E, topk, quant, limit
                    )
                )
            df = pd.DataFrame(df)
            aiter.logger.info(
                "fused_moe FP8 deterministic summary, %s (markdown):\n%s",
                quant,
                df.to_markdown(index=False),
            )
        return 0

    df = []
    for (model_dim, inter_dim, E, topk), token in itertools.product(
        args.shape, args.token
    ):
        df.append(test_fused_moe_mxfp4(token, model_dim, inter_dim, E, topk))
    df = pd.DataFrame(df)
    aiter.logger.info(
        "fused_moe deterministic summary (markdown):\n%s", df.to_markdown(index=False)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
