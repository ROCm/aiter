# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""fused_moe(deterministic=True) for BF16 (QuantType.No) MoE on gfx942.

A token's output must be bitwise the same whatever the batch it is in and from
run to run, including across the token counts where the deterministic tile
height grows (where the experts average 16 and 32 rows) and where the default
switches kernels, and every element must be within rounding of a reference
that rounds where the kernels round (``_oracle``). The default adds the top-k
partials with atomics (CK without a clamp, the FlyDSL a16w16 kernels with one),
so the batch check finds differences with deterministic=False. SiLU without a
clamp and with two clamps, and SwiGLU with its default clamp, another clamp and
none, are covered.

Run (the checks, then a latency sweep of the default and the deterministic
path that ends in a markdown table):
    python3 op_tests/test_moe_bf16_deterministic.py
    python3 op_tests/test_moe_bf16_deterministic.py -t 1 256 1024 16384 -l 0 7
    pytest op_tests/test_moe_bf16_deterministic.py -q
"""

import argparse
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
    _flydsl_stage1_wrapper,
    ck_moe_stage1,
    fused_moe,
    get_2stage_cfgs,
)
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.moe_common import GateMode
from aiter.ops.shuffle import shuffle_weight
from aiter.test_common import benchmark, checkAllclose, run_perftest

SUPPORTED_GFX = ["gfx942"]

_SKIP = pytest.mark.skipif(
    get_gfx_runtime() not in SUPPORTED_GFX,
    reason="fused_moe(deterministic=True) with bf16 weights requires gfx942",
)

# Main test shape: hidden, intermediate, experts, topk.
_SHAPE = (2048, 768, 128, 8)
# Token counts on both sides of where the deterministic tile height grows (16 to
# 32 at 256 tokens, 32 to 64 at 512 for the main shape; 128 and 256 for the
# small one), and of the default's switches: CK's tile height, the untuned
# a16w16 tile height (2,048), and the gfx942 whole-graph configs a tuned row can
# pick (batch-1 at 2, split-K decode tiles to 16, BLOCK_K 64 to 256).
_PREFIXES = (
    1, 2, 3, 16, 17, 31, 64, 127, 128, 255, 256, 257, 511, 512, 513, 1024, 2047,
    2048, 2049,
)  # fmt: skip
_M = 2304
_INF = float("inf")
# One bf16 ulp, relative to the value it is next to.
_ULP = 2.0**-7
# See _oracle.
_FLIP_SIGMAS = 1.0


def _problem(M, model_dim, inter_dim, E, topk, seed=0, row_scale=None):
    """Inputs, weights and routes: topk distinct experts per token with fp32
    weights summing to one."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    inp = torch.randn((M, model_dim), device="cuda")
    if row_scale is not None:
        inp = inp * row_scale[:, None]
    inp = inp.to(dtypes.bf16)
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


def _run(p, rows, deterministic, activation=ActivationType.Silu, **kwargs):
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


def _bits(out, rows, model_dim):
    """The bits of a result, once it is checked to be a contiguous bf16
    [rows, model_dim] tensor (torch.equal on values would take -0 for +0)."""
    assert out.dtype == dtypes.bf16, f"result dtype {out.dtype}"
    assert tuple(out.shape) == (rows, model_dim), f"result shape {tuple(out.shape)}"
    assert out.is_contiguous(), "result not contiguous"
    return out.view(torch.int16)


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


def _oracle(p, activation, limit):
    """fp32 MoE rounded to bf16 where the kernels round, and a tolerance for each
    element; also the unrounded fp32 result.

    The kernels accumulate both GEMMs in fp32 and round three times: the
    activation h, each route's weighted output r_k = w_k * (h_k @ W2^T), and
    the sum of the routes, added in slot order in fp32. ``staged`` rounds at the
    same points, so it and the kernel differ only where their fp32 values
    (accumulated in another order, or with another exp) land on different
    sides of a rounding boundary, by one ulp, at most 2**-7 of the value:

    * the sum, and each r_k: 2**-7 * (|out| + sum_k |r_k|);
    * h: the elements that round the other way are few and their signs are
      independent, so each output element moves by a few times
      2**-7 * sum_k w_k * sqrt(sum_j (h_kj * W2_ij)**2), the standard
      deviation of a one-ulp move of every h element; _FLIP_SIGMAS of them.

    On MI300X over this file's shapes the kernel stays within 0.37 of this
    tolerance (0.68 without the h term), while a row 3% off exceeds it
    somewhere in every row (by 1.27x at least; with 4 sigmas no row does).

    A dropped route (id -1) contributes zero.
    """
    limit = _act_limit(activation, limit)
    inp, w1, w2 = p["inp"], p["w1_raw"], p["w2_raw"]
    ids, weights = p["topk_ids"], p["topk_weights"]
    M, model_dim = inp.shape
    topk = ids.shape[1]
    routes = torch.zeros((M, topk, model_dim), device=inp.device)
    flip = torch.zeros((M, model_dim), device=inp.device)
    ref = torch.zeros((M, model_dim), device=inp.device)
    for expert in range(w1.shape[0]):
        rows, slots = torch.where(ids == expert)
        if rows.numel() == 0:
            continue
        gate, up = F.linear(inp[rows].float(), w1[expert].float()).chunk(2, dim=-1)
        hidden = _activation(gate, up, activation, limit)
        w = weights[rows, slots, None].float()
        down = w2[expert].float()
        ref.index_add_(0, rows, F.linear(hidden, down) * w)
        hidden = hidden.to(dtypes.bf16).float()
        routes[rows, slots] = (F.linear(hidden, down) * w).to(dtypes.bf16).float()
        flip.index_add_(0, rows, F.linear(hidden * hidden, down * down).sqrt() * w)
    staged = torch.zeros((M, model_dim), device=inp.device)
    for k in range(topk):
        staged = staged + routes[:, k]
    staged = staged.to(dtypes.bf16).float()
    tol = _ULP * (staged.abs() + routes.abs().sum(dim=1) + _FLIP_SIGMAS * flip)
    return {"staged": staged, "tol": tol, "ref": ref}


def _beyond_rounding(out, oracle):
    """Elements of ``out`` outside the oracle's tolerance (NaN included)."""
    return ~((out.float() - oracle["staged"]).abs() <= oracle["tol"])


def _assert_within_rounding(out, oracle, what=""):
    bad = _beyond_rounding(out, oracle)
    n = int(bad.sum())
    if n:
        r, c = bad.nonzero()[0].tolist()
        raise AssertionError(
            f"{what}{n} elements beyond rounding of the reference; first [{r}, {c}]: "
            f"{out[r, c].item()} vs {oracle['staged'][r, c].item()} "
            f"(tolerance {oracle['tol'][r, c].item():.3e})"
        )


def _check_accuracy(p, out, activation, limit):
    """Within rounding of the reference with the clamp the call asks for, and
    not of the unclamped one when there is a clamp."""
    _assert_within_rounding(out, _oracle(p, activation, limit))
    if _act_limit(activation, limit) is not None:
        n = int(_beyond_rounding(out, _oracle(p, activation, _INF)).sum())
        assert n >= 100, f"clamp not applied: {n} elements differ from no clamp"


def _mismatches(p, out, deterministic, prefixes=_PREFIXES, alone=(1000,), **kw):
    """The calls whose bits differ from ``out``, the full batch's result:
    "repeat" for repeats of the full batch, "batch" for leading slices of it
    and tokens alone."""
    M, model_dim = out.shape
    want = _bits(out, M, model_dim)
    found = {"repeat": [], "batch": []}
    for i in range(2):
        got = _bits(_run(p, slice(None), deterministic, **kw), M, model_dim)
        if not torch.equal(got, want):
            found["repeat"].append(f"call {i + 2}")
    for k in prefixes:
        got = _bits(_run(p, slice(0, k), deterministic, **kw), k, model_dim)
        if not torch.equal(got, want[:k]):
            found["batch"].append(f"first {k} tokens")
    for i in alone:
        got = _bits(_run(p, slice(i, i + 1), deterministic, **kw), 1, model_dim)
        if not torch.equal(got, want[i : i + 1]):
            found["batch"].append(f"token {i} alone")
    return found


_NONE_FOUND = {"repeat": [], "batch": []}


@pytest.fixture
def untuned(monkeypatch):
    """The default's untuned dispatch (test_default_dispatch_unchanged): CK
    without a clamp, the atomic a16w16 kernels with one."""
    monkeypatch.setenv("AITER_BYPASS_TUNE_CONFIG", "1")
    get_2stage_cfgs.cache_clear()
    fused_moe_module._staged_2stage_cfgs.cache_clear()
    yield
    get_2stage_cfgs.cache_clear()
    fused_moe_module._staged_2stage_cfgs.cache_clear()


@_SKIP
@pytest.mark.parametrize(
    "model_dim,inter_dim,E,topk",
    [_SHAPE, (4096, 512, 128, 8), (1024, 256, 32, 4)],
)
@pytest.mark.parametrize("limit", [None, 7.0, 10.0])
def test_deterministic_silu(model_dim, inter_dim, E, topk, limit):
    """SiLU without a clamp and with two clamps: the main shape, the a16w16
    server shape and a small one."""
    p = _problem(_M, model_dim, inter_dim, E, topk)
    kw = {"swiglu_limit": limit}
    out = _run(p, slice(None), True, **kw)
    _check_accuracy(p, out, ActivationType.Silu, limit)
    assert _mismatches(p, out, True, **kw) == _NONE_FOUND


@_SKIP
@pytest.mark.parametrize("limit", [None, 10.0, _INF])
def test_deterministic_swiglu(limit):
    """SwiGLU: None clamps at its default, 7; inf does not clamp."""
    p = _problem(_M, *_SHAPE)
    kw = {"activation": ActivationType.Swiglu, "swiglu_limit": limit}
    out = _run(p, slice(None), True, **kw)
    _check_accuracy(p, out, ActivationType.Swiglu, limit)
    assert _mismatches(p, out, True, **kw) == _NONE_FOUND


@_SKIP
def test_deterministic_silu_sentinels_do_not_clamp():
    """None, 0 and inf are the same unclamped SiLU, bitwise."""
    p = _problem(64, *_SHAPE)
    want = _bits(_run(p, slice(None), True), 64, _SHAPE[0])
    for limit in (0.0, _INF):
        got = _run(p, slice(None), True, swiglu_limit=limit)
        assert torch.equal(_bits(got, 64, _SHAPE[0]), want), f"limit {limit}"
    got = _bits(_run(p, slice(None), True, swiglu_limit=7.0), 64, _SHAPE[0])
    assert not torch.equal(got, want), "a clamp at 7 changes nothing"


@_SKIP
@pytest.mark.parametrize(
    "activation,limit",
    [
        (ActivationType.Silu, None),
        (ActivationType.Silu, 7.0),
        (ActivationType.Silu, 10.0),
        (ActivationType.Swiglu, None),
        (ActivationType.Swiglu, 10.0),
    ],
)
def test_default_is_not_batch_invariant(untuned, activation, limit):
    """Negative control: with deterministic=False the batch check finds tokens
    whose bits depend on the batch, for each clamp the deterministic tests use
    on the main shape."""
    p = _problem(_M, *_SHAPE)
    kw = {"activation": activation, "swiglu_limit": limit}
    out = _run(p, slice(None), False, **kw)
    found = _mismatches(p, out, False, **kw)
    assert found["batch"], f"no batch dependence found; repeats: {found['repeat']}"


@_SKIP
@pytest.mark.parametrize("M,tile_m", [(64, 16), (384, 32), (2304, 64)])
def test_deterministic_repeatable_at_each_tile(M, tile_m):
    """Ten identical calls at each tile height give the same bits: a kernel can
    vary from run to run at one tile only."""
    _, _, E, topk = _SHAPE
    assert fused_moe_module._deterministic_bf16_block_m(M, topk, E) == tile_m
    p = _problem(M, *_SHAPE)
    kw = {"swiglu_limit": 7.0}
    want = _bits(_run(p, slice(None), True, **kw), M, _SHAPE[0])
    for i in range(9):
        got = _bits(_run(p, slice(None), True, **kw), M, _SHAPE[0])
        assert torch.equal(got, want), f"call {i + 2}"


@_SKIP
def test_deterministic_across_16384_tokens():
    """A large batch, across 4,096 and 16,384 tokens (where the untuned default's
    tile height grows from 32 to 64)."""
    M = 16400
    p = _problem(M, *_SHAPE)
    kw = {"swiglu_limit": 7.0}
    out = _run(p, slice(None), True, **kw)
    _check_accuracy(p, out, ActivationType.Silu, 7.0)
    found = _mismatches(
        p, out, True, prefixes=(4096, 16383, 16384, 16385), alone=(0, 16390), **kw
    )
    assert found == _NONE_FOUND


@_SKIP
@pytest.mark.parametrize("deterministic", [True, False])
def test_sorted_intermediate_past_4gib(deterministic):
    """Stage 1 stores past 4 GiB of sorted intermediate (66,000 tokens at
    intermediate 4,096: 1.01 * 2**32 bytes), where a 32-bit store offset wraps.
    The default path shares the stage-1 kernel, so it is checked too (its bf16
    atomic adds are not staged, so against a loose fp32 bound)."""
    M, model_dim = 66000, 2048
    p = _problem(M, model_dim, 4096, 128, 8)
    kw = {"swiglu_limit": 7.0}
    out = _run(p, slice(None), deterministic, **kw)
    for rows in (slice(0, 64), slice(M // 2, M // 2 + 64), slice(M - 64, M)):
        sub = {
            k: v[rows] if k in ("inp", "topk_ids", "topk_weights") else v
            for k, v in p.items()
        }
        oracle = _oracle(sub, ActivationType.Silu, 7.0)
        if deterministic:
            _assert_within_rounding(out[rows], oracle, f"rows {rows}: ")
            alone = _bits(_run(p, rows, True, **kw), 64, model_dim)
            assert torch.equal(alone, _bits(out[rows], 64, model_dim)), f"{rows}"
        else:
            err = (out[rows].float() - oracle["ref"]).abs()
            n = int((~(err <= 0.02 + 0.02 * oracle["ref"].abs())).sum())
            assert n == 0, f"rows {rows}: {n} elements off the fp32 reference"
    del out
    torch.cuda.empty_cache()


@_SKIP
@pytest.mark.parametrize("M", [1, 8, 64, 300])
def test_deterministic_zero_and_dropped_routes(M):
    """Routes with zero weight must not change a token's result: half the tokens
    keep only their first route, which goes to expert 0. Dropped routes
    (topk_ids -1) give the same bits as zero-weight ones whatever their weight,
    and a token whose routes are all dropped gives zeros."""
    p = _problem(M, *_SHAPE)
    model_dim, _, E, _ = _SHAPE
    # The shift keeps a token's experts distinct.
    p["topk_ids"] = (p["topk_ids"] - p["topk_ids"][:, :1]) % E
    p["topk_weights"][::2, 1:] = 0
    kw = {"swiglu_limit": 7.0}
    out = _run(p, slice(None), True, **kw)
    _check_accuracy(p, out, ActivationType.Silu, 7.0)
    want = _bits(out, M, model_dim)
    assert _mismatches(p, out, True, prefixes=(), alone=range(min(M, 4)), **kw) == (
        _NONE_FOUND
    )
    p["topk_ids"][::2, 1:] = -1
    got = _bits(_run(p, slice(None), True, **kw), M, model_dim)
    assert torch.equal(got, want), "dropped routes differ from zero-weight routes"
    p["topk_weights"][::2, 1:] = 0.5
    got = _bits(_run(p, slice(None), True, **kw), M, model_dim)
    assert torch.equal(got, want), "a dropped route's weight changes the result"
    p["topk_ids"][-1] = -1
    got = _bits(_run(p, slice(None), True, **kw), M, model_dim)
    assert torch.equal(got[:-1], want[:-1]), "dropping a token changes others"
    assert not got[-1].any().item(), "a token with every route dropped is not 0"


@_SKIP
@pytest.mark.parametrize("capacity,local", [(2, 1), (8, 3), (8, 0), (300, 129)])
def test_deterministic_num_local_tokens(capacity, local):
    """With num_local_tokens below the batch capacity, the local tokens match the
    same tokens run alone and the rest of the output is +0, whatever the memory
    the call is given held before."""
    model_dim, _, _, topk = _SHAPE
    p = _problem(capacity, *_SHAPE)
    n_local = torch.tensor([local], dtype=dtypes.i32, device="cuda")
    alone = _run(p, slice(0, local), True) if local else None
    for _ in range(2):
        # Leave NaN in the memory the call's allocations will reuse.
        torch.full(
            (8 * capacity * topk * model_dim,),
            torch.nan,
            dtype=dtypes.bf16,
            device="cuda",
        )
        got = _bits(
            _run(p, slice(None), True, num_local_tokens=n_local), capacity, model_dim
        )
        if local:
            assert torch.equal(got[:local], _bits(alone, local, model_dim))
        assert not got[local:].any().item(), "rows past the local tokens are not +0"


@_SKIP
def test_deterministic_output_buffer_and_strided_input():
    """An output buffer the caller gives is returned and every element of it
    written; a strided input gives the same bits as a contiguous one."""
    M, model_dim = 300, _SHAPE[0]
    p = _problem(M, *_SHAPE)
    kw = {"swiglu_limit": 7.0}
    want = _bits(_run(p, slice(None), True, **kw), M, model_dim)
    buf = torch.full((M, model_dim), torch.nan, dtype=dtypes.bf16, device="cuda")
    got = _run(p, slice(None), True, output=buf, **kw)
    assert got is buf, "the output buffer is not returned"
    assert torch.equal(_bits(buf, M, model_dim), want)
    wide = torch.zeros((M, 2 * model_dim), dtype=dtypes.bf16, device="cuda")
    wide[:, :model_dim] = p["inp"]
    p["inp"] = wide[:, :model_dim]
    assert not p["inp"].is_contiguous()
    got = _bits(_run(p, slice(None), True, **kw), M, model_dim)
    assert torch.equal(got, want), "a strided input changes the result"


@_SKIP
@pytest.mark.parametrize("limit", [None, 7.0])
def test_deterministic_mixed_amplitude_rows(limit):
    """Rows whose inputs span four orders of magnitude are each within rounding
    of the reference, not only relative to the largest."""
    torch.manual_seed(1)
    scale = 10 ** torch.linspace(-3, 1, _M, device="cuda")[torch.randperm(_M)]
    p = _problem(_M, *_SHAPE, row_scale=scale)
    kw = {"swiglu_limit": limit}
    out = _run(p, slice(None), True, **kw)
    _check_accuracy(p, out, ActivationType.Silu, limit)
    assert _mismatches(p, out, True, prefixes=(1, 300), **kw) == _NONE_FOUND


@_SKIP
def test_deterministic_cancelling_routes():
    """Routes that nearly cancel: experts come in pairs with the same W1 and
    opposite W2, and a token takes both experts of a pair with weights 1.5%
    apart, so its output is small next to each route."""
    _, _, E, topk = _SHAPE
    p = _problem(_M, *_SHAPE)
    w1, w2 = p["w1_raw"].clone(), p["w2_raw"].clone()
    w1[1::2] = w1[0::2]
    w2[1::2] = -w2[0::2]
    pairs = torch.rand((_M, E // 2), device="cuda").argsort(dim=1)[:, : topk // 2]
    ids = torch.stack([2 * pairs, 2 * pairs + 1], dim=2).flatten(1)
    weights = (torch.rand((_M, topk // 2), device="cuda") + 0.5)[:, :, None]
    weights = torch.cat([weights, weights * (1 - 2**-6)], dim=2).flatten(1)
    p.update(
        w1_raw=w1,
        w2_raw=w2,
        w1=shuffle_weight(w1),
        w2=shuffle_weight(w2),
        topk_ids=ids.to(dtypes.i32),
        topk_weights=weights,
    )
    kw = {"swiglu_limit": 7.0}
    out = _run(p, slice(None), True, **kw)
    # The output is a small remainder of large routes, so the clamp's effect on
    # it is within their rounding; the other tests check the clamp.
    _assert_within_rounding(out, _oracle(p, ActivationType.Silu, 7.0))
    assert _mismatches(p, out, True, **kw) == _NONE_FOUND


@_SKIP
def test_deterministic_topk_above_128():
    """Route slots 128 and above (the sorted ids keep the slot in 8 bits), with
    and without num_local_tokens, whose sort padding carries slot topk."""
    model_dim, inter_dim, E, topk = 128, 128, 256, 130
    M, local = 5, 3
    p = _problem(M, model_dim, inter_dim, E, topk)
    out = _run(p, slice(None), True)
    _check_accuracy(p, out, ActivationType.Silu, None)
    assert _mismatches(p, out, True, prefixes=(1, 3), alone=range(M)) == _NONE_FOUND
    n_local = torch.tensor([local], dtype=dtypes.i32, device="cuda")
    got = _bits(_run(p, slice(None), True, num_local_tokens=n_local), M, model_dim)
    assert torch.equal(got[:local], _bits(out, M, model_dim)[:local])
    assert not got[local:].any().item(), "rows past the local tokens are not +0"


@_SKIP
def test_oracle_catches_small_errors():
    """The accuracy check fails an output whose lowest-amplitude row is zeroed,
    or is 3% too large, which a tolerance relative to the batch's largest
    value would pass."""
    torch.manual_seed(2)
    scale = 10 ** torch.linspace(-2, 0, 256, device="cuda")
    p = _problem(256, *_SHAPE, row_scale=scale)
    oracle = _oracle(p, ActivationType.Silu, 7.0)
    good = oracle["staged"].to(dtypes.bf16)
    _assert_within_rounding(good, oracle)
    for bad_row in (torch.zeros_like(good[0]), good[0].float() * 1.03):
        bad = good.clone()
        bad[0] = bad_row
        assert _beyond_rounding(bad, oracle)[0].any().item()
        assert not _beyond_rounding(bad, oracle)[1:].any().item()


@_SKIP
def test_deterministic_rejects_unsupported(monkeypatch):
    """Configurations the deterministic path cannot run raise instead of running a
    path whose results would depend on the batch or be wrong."""
    E, model_dim, inter_dim = 4, 256, 128
    p = _problem(8, model_dim, inter_dim, E, 2)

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
    rejects(r"block_size_M=32 \(uses 16\)", block_size_M=32)
    rejects("padding", hidden_pad=128)
    rejects(
        "per-expert bias",
        bias1=torch.zeros((E, 2 * inter_dim), dtype=torch.float32, device="cuda"),
    )
    q = _problem(8, 192, inter_dim, E, 2)
    rejects("hidden size 192", inp=q["inp"], w1=q["w1"], w2=q["w2"])
    monkeypatch.setattr(fused_moe_module, "get_gfx_runtime", lambda: "gfx950")
    rejects("gfx942 only")


def test_deterministic_bf16_guard_limits(monkeypatch):
    """The guard's bounds, without a GPU: top-k at most 255 (the sorted ids keep
    the slot in 8 bits), the input under 2**31 bytes and the per-route output
    under 2**32 (32-bit offsets), and weights in
    the (16, 16) layout unpadded."""
    monkeypatch.setattr(fused_moe_module, "get_gfx_runtime", lambda: "gfx942")
    check = fused_moe_module._check_deterministic_bf16_supported
    weight = types.SimpleNamespace(
        is_shuffled=True,
        aiter_shuffle_layout=(16, 16),
        aiter_shuffle_is_guinterleave=False,
    )
    base = {
        "dtype": dtypes.bf16,
        "input_dtype": dtypes.bf16,
        "q_dtype_w": dtypes.bf16,
        "q_dtype_a": None,
        "q_dtype_a2": None,
        "activation": ActivationType.Silu,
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
        "tokens": 16,
        "topk": 8,
        "experts": 128,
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
    # Untagged (legacy) shuffled weights are taken to be (16, 16).
    check(**{**base, "w1": types.SimpleNamespace(is_shuffled=True)})
    check(**{**base, "experts": 256, "topk": 255})
    rejects(r"top-k 256 \(at most 255\)", experts=512, topk=256)
    # Per-route output: tokens * 8 * 2048 * 2 bytes reaches 2**32 at 131,072.
    check(**{**base, "tokens": 131071})
    rejects(r"per-route output 4294967296 bytes", tokens=131072)
    # The sorted intermediate has no limit (stage 1 stores it per m-block).
    check(**{**base, "model_dim": 128, "inter_dim": 4096, "tokens": 66000})
    # Input: tokens * 8192 * 2 bytes reaches 2**31 at 131,072 (binding at top-k 1).
    wide = {"model_dim": 8192, "topk": 1}
    check(**{**base, **wide, "tokens": 131071})
    rejects(r"input 2147483648 bytes", **wide, tokens=131072)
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


def test_reduce_names_registered_but_not_searched():
    """The a16w16 reduce names deterministic mode pins are registered; the list
    the tuner and moev2 search stays atomic-only."""
    from aiter.ops.flydsl.moe_kernels import (
        get_flydsl_kernel_params,
        get_flydsl_stage2_kernels_a16w16,
    )

    for tile_m in (16, 32, 64):
        params = get_flydsl_kernel_params(
            f"flydsl_moe2_abf16_wbf16_bf16_t{tile_m}x128x128_reduce"
        )
        assert params is not None and params["mode"] == "reduce"
    for name in ("t128x128x128_reduce", "t32x128x256_reduce"):
        assert get_flydsl_kernel_params(f"flydsl_moe2_abf16_wbf16_bf16_{name}") is None
    searched = get_flydsl_stage2_kernels_a16w16("bf16")
    assert searched and all(k["mode"] == "atomic" for k in searched.values())


@pytest.mark.parametrize("limit,stage1", [(None, ck_moe_stage1), (7.0, None)])
def test_default_dispatch_unchanged(monkeypatch, limit, stage1):
    """deterministic=False still selects CK without a clamp and the atomic a16w16
    kernels with one, for the main shape."""
    monkeypatch.setenv("AITER_BYPASS_TUNE_CONFIG", "1")
    monkeypatch.setattr(fused_moe_module, "get_gfx", lambda: "gfx942")
    monkeypatch.setattr(fused_moe_module, "get_gfx_runtime", lambda: "gfx942")
    get_2stage_cfgs.cache_clear()
    model_dim, inter_dim, E, topk = _SHAPE
    try:
        for token, tile_m in ((4, 16), (2048, 32), (16384, 64)):
            md = get_2stage_cfgs(
                token=token,
                model_dim=model_dim,
                inter_dim=inter_dim,
                expert=E,
                topk=topk,
                dtype=dtypes.bf16,
                q_dtype_a=dtypes.bf16,
                q_dtype_w=dtypes.bf16,
                q_type=QuantType.No,
                use_g1u1=True,
                activation=ActivationType.Silu,
                doweight_stage1=False,
                hidden_pad=0,
                intermediate_pad=0,
                is_shuffled=True,
                opus_weights_shuffled=True,
                swiglu_limit=limit,
            )
            func = getattr(md.stage1, "func", md.stage1)
            if stage1 is not None:
                assert func is stage1
                continue
            assert func is _flydsl_stage1_wrapper
            assert md.block_m == tile_m
            assert md.stage2.keywords["kernelName"] == (
                f"flydsl_moe2_abf16_wbf16_bf16_t{tile_m}x128x128_atomic"
            )
    finally:
        get_2stage_cfgs.cache_clear()


@benchmark()
def test_fused_moe_bf16(token, model_dim, inter_dim, E, topk, limit):
    """The default and the deterministic path (SiLU).

    ``us`` is run_perftest's warmed GPU time: the kernels' summed durations
    for one call, from the profiler, averaged over its iterations after the
    first and outliers are left out; host dispatch and compilation are not in
    it. TFLOPS and TB/s are useful work over that time (the two GEMMs; the
    weights of the experts the tokens use, the input and the output), not
    measured traffic: sorting, the sorted intermediate and the deterministic
    path's per-route output are not counted. ``err`` is checkAllclose's
    mismatch fraction against the unrounded fp32 reference, reported only: bf16
    summation-order noise alone puts the default path near 5%. Both paths must
    be finite with logits_diff (1 - cosine-like similarity, as in
    test_moe_2stage) at most 1e-3; the deterministic path must also be within
    rounding of the staged reference.
    """
    p = _problem(token, model_dim, inter_dim, E, topk)
    kw = {"swiglu_limit": limit}
    oracle = _oracle(p, ActivationType.Silu, limit)
    candidates = {"default": False, "deterministic": True}

    flops = 2 * token * topk * 3 * model_dim * inter_dim
    used = p["topk_ids"].unique().numel()
    nbytes = used * 3 * model_dim * inter_dim * 2 + 2 * (2 * token * model_dim)

    ret = {"gfx": get_gfx_runtime()}
    for name, deterministic in candidates.items():
        # One copy of the arguments: rotating copies of every expert's weights
        # would not fit in memory.
        out, us = run_perftest(
            _run, p, slice(None), deterministic, num_rotate_args=1, **kw
        )
        _bits(out, token, model_dim)
        if deterministic:
            _assert_within_rounding(out, oracle, f"{name}, token={token}: ")
        err = checkAllclose(
            oracle["ref"],
            out.to(dtypes.fp32),
            rtol=1e-2,
            atol=1e-2,
            msg=f"{name} token={token}: ",
            printLog=False,
        )
        x, y = oracle["ref"].double(), out.double()
        logits_diff = (1 - 2 * (x * y).sum() / (x * x + y * y).sum()).item()
        assert out.isfinite().all().item(), f"{name}, token={token}: not finite"
        assert logits_diff <= 1e-3, f"{name}, token={token}: {logits_diff=:.2e}"
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
        ret[f"{name} logits_diff"] = logits_diff
    return ret


test_fused_moe_bf16.__test__ = False


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "fused_moe(deterministic=True) with bf16 weights unsupported on %s; "
            "skipping",
            get_gfx_runtime(),
        )
        return 0

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="fused_moe(deterministic=True) for BF16 MoE: checks and latency",
    )
    parser.add_argument(
        "-t",
        "--token",
        type=int,
        nargs="*",
        default=[1, 8, 32, 128, 256, 1024, 4096, 16384],
        help="""Tokens.
    e.g.: -t 1 256""",
    )
    parser.add_argument(
        "-s",
        "--shape",
        type=dtypes.str2tuple,
        nargs="*",
        default=[_SHAPE],
        help="""model_dim, inter_dim, experts, topk.
    e.g.: -s 2048,768,128,8""",
    )
    parser.add_argument(
        "-l",
        "--limit",
        type=float,
        nargs="*",
        default=[0.0, 7.0],
        help="""SiLU swiglu_limit; 0 is unset (the default runs CK), a finite value
    runs the default on the FlyDSL a16w16 kernels.
    e.g.: -l 0 7""",
    )
    args = parser.parse_args()

    aiter.logger.info("fused_moe deterministic bf16: running correctness checks...")
    status = pytest.main([__file__, "-q", "-p", "no:cacheprovider"])
    if status != pytest.ExitCode.OK:
        aiter.logger.error(
            "fused_moe deterministic bf16: checks failed (pytest exit %s); "
            "skipping perf sweep",
            int(status),
        )
        return 1

    df = []
    for (model_dim, inter_dim, E, topk), limit, token in itertools.product(
        args.shape, args.limit, args.token
    ):
        df.append(test_fused_moe_bf16(token, model_dim, inter_dim, E, topk, limit))
    df = pd.DataFrame(df)
    aiter.logger.info(
        "fused_moe deterministic bf16 summary (markdown):\n%s",
        df.to_markdown(index=False),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
