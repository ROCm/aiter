# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""fused_moe(deterministic=True) for MXFP4 MoE on gfx950 and BF16 MoE on gfx942.

A token's output must be bitwise the same whatever the batch it is in and from
run to run, including across the token counts where the default changes its
kernels, tiles or activation dtype, and it must be as accurate as the
default. The MXFP4 path takes gate/up-interleaved weights and MXFP8
activations, as the default does from 256 tokens. SwiGLU and SiLU experts are
covered.

Run (the checks, then a latency sweep of the default and the deterministic
path that ends in a markdown table; on gfx942 the checks only):
    python3 op_tests/test_moe_mxfp4_deterministic.py
    python3 op_tests/test_moe_mxfp4_deterministic.py -t 1 256 -s 3072,3072,128,4
    pytest op_tests/test_moe_mxfp4_deterministic.py -q
"""

import argparse
import dataclasses
import functools
import itertools
import sys
import types

import pandas as pd
import pytest
import torch
import torch.nn.functional as F

import aiter
import aiter.fused_moe as fused_moe_module
from aiter import ActivationType, QuantType, dtypes
from aiter.fused_moe import (
    fused_moe,
    fused_topk,
    torch_moe_stage1,
    torch_moe_stage2,
)
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.moe_common import GateMode
from aiter.ops.shuffle import (
    shuffle_scale_a16w4,
    shuffle_weight,
    shuffle_weight_a16w4,
)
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
    for _ in range(2):
        dropped = _run(p, slice(None), ActivationType.Swiglu, True, **kw)
        assert torch.equal(
            dropped, out
        ), "dropped routes differ from zero-weight routes"


@_SKIP
@pytest.mark.parametrize("use_mask", [False, True])
def test_reduction_skips_dropped_routes(use_mask):
    """The stage-2 reduction with skip_dropped leaves out slots whose topk_ids
    are -1, whose rows are never written (NaN here), also together with the
    expert-parallel mask."""
    from aiter.ops.flydsl.moe_kernels import _run_moe_reduction

    token, topk, model_dim, E = 64, 4, 512, 8
    gen = torch.Generator(device="cuda").manual_seed(0)
    topk_ids = torch.randint(0, E, (token, topk), generator=gen, device="cuda")
    topk_ids[::2, 1:] = -1
    topk_ids[1::4, 0] = -1
    topk_ids = topk_ids.to(dtypes.i32)
    # Small integers, so every sum is exact in bf16.
    target = torch.randint(
        1, 9, (token * topk, model_dim), generator=gen, device="cuda"
    ).to(dtypes.bf16)
    target[topk_ids.view(-1) < 0] = float("nan")
    expert_mask = torch.tensor([1, 0] * (E // 2), dtype=dtypes.i32, device="cuda")
    keep = topk_ids >= 0
    if use_mask:
        keep &= expert_mask[topk_ids.clamp(min=0).long()] != 0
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
    )
    assert torch.equal(out, ref.sum(1).to(dtypes.bf16))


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
    with pytest.raises(NotImplementedError, match="block_size_M"):
        call(block_size_M=128)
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
    one. Returns the list the calls' tile heights are added to."""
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
    out = _bf16_run(p, slice(None), True)
    _check_accuracy(p, out, ActivationType.Silu, None)
    found = _bf16_mismatches(p, out, True)
    assert found["repeat"] == [], "the control does not repeat"
    assert found["batch"], "the batch check missed a batch-dependent kernel choice"


@_BF16_SKIP
@pytest.mark.parametrize("limit", [None, 7.0])
def test_bf16_direct_launch_matches_two_stage(monkeypatch, limit):
    """The whole-MoE launch gives the bits of the generic two-stage path with the
    same kernels, also into a caller's output and with num_local_tokens. The token
    counts reach every tile height (16, 32 and 64 rows)."""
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
    used = _use_two_stage_launch(monkeypatch)
    generic = results()
    assert len(used) == len(generic)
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
    if two_stage:
        _use_two_stage_launch(monkeypatch)
    model_dim, _, E, topk = _BF16_SHAPE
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
        fused_moe_module._check_deterministic_bf16_shapes(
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
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    cpu, gpu = torch.device("cpu"), torch.device("cuda", 0)
    check = fused_moe_module._check_deterministic_bf16_supported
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


def main():
    if get_gfx_runtime() == "gfx942":
        # The bf16 checks; the latency sweep below is for the MXFP4 path.
        return int(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "fused_moe(deterministic=True) unsupported on %s; skipping",
            get_gfx_runtime(),
        )
        return 0

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="fused_moe(deterministic=True) for MXFP4 MoE: checks and latency",
    )
    parser.add_argument(
        "-t",
        "--token",
        type=int,
        nargs="*",
        default=[1, 8, 32, 128, 256, 1024, 4096],
        help="""Tokens.
    e.g.: -t 1 256""",
    )
    parser.add_argument(
        "-s",
        "--shape",
        type=dtypes.str2tuple,
        nargs="*",
        default=[(3072, 3072, 128, 4), (6144, 1536, 129, 5)],
        help="""model_dim, inter_dim, experts, topk (gpt-oss-120b; MiniMax-M3 at TP2).
    e.g.: -s 3072,3072,128,4""",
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
