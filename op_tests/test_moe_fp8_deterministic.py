# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""fused_moe(deterministic=True) for FP8 MoE on gfx942.

Both FP8 weight schemes: one scale per 128x128 block (QuantType.per_128x128,
which fused_moe reads as per_1x128) and one per output channel
(QuantType.per_Token, PTPC), at the routed-expert shape of North Mini Code
(hidden 2048, intermediate 768, 128 experts, top-k 8) and its widths under
tensor parallelism.

A token's output must be bitwise the same whatever the batch it is in and from
call to call, across the token counts where the default changes its pipeline,
with swiglu_limit unset and set, and it must stay close to a float64
reference. The same checks fail with deterministic=False (the negative
control).

The mode runs one pipeline and lets the token count choose the height of its
row blocks (tiles of 16, 32 or 64 rows). That is batch invariant only if a
token has the same bits on every tile, which is asserted here for every tile
that runs a shape.

The reference is float64 on the CPU: the two GEMMs, the clamp, the activation
and the routing sum are exact, and the activations are quantized where aiter's
own FP8 quantizer puts them (the kernels read its output, so a reference with
another tie-breaking would grade the quantizer and not the MoE). The error is
the relative L2 error of each token's row, and its maximum over the rows is
what is asserted and reported.

Run (the checks, then a GPU-time sweep of the default and the deterministic
path that ends in a markdown table):
    python3 op_tests/test_moe_fp8_deterministic.py
    python3 op_tests/test_moe_fp8_deterministic.py -t 1 64 -q per_Token -l 7
    pytest op_tests/test_moe_fp8_deterministic.py -q
"""

import argparse
import functools
import itertools
import math
import statistics
import sys
import time

import pandas as pd
import pytest
import torch
import torch.profiler as tpf

import aiter
import aiter.fused_moe as fused_moe_module
from aiter import ActivationType, QuantType, dtypes
from aiter.fused_moe import fused_moe, fused_topk
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.moe_common import GateMode
from aiter.ops.moe_limits import SWIGLU_DEFAULT_LIMIT, normalize_swiglu_limit
from aiter.ops.shuffle import shuffle_weight
from aiter.test_common import benchmark, run_perftest

SUPPORTED_GFX = ["gfx942"]

_SKIP = pytest.mark.skipif(
    get_gfx_runtime() not in SUPPORTED_GFX,
    reason="fused_moe(deterministic=True) with FP8 weights requires gfx942",
)

# QuantType names as vLLM passes them.
_QUANTS = ("per_128x128", "per_Token")
# model_dim, inter_dim, experts, topk of North Mini Code's routed experts.
_SHAPE = (2048, 768, 128, 8)
# Rows of the one input batch every check slices, so that row r holds the same
# token and routing at every batch size.
_M = 2304
# Token counts on both sides of where the default changes its pipeline for
# these weights: split-K in stage 1 up to 4 tokens (block scales, no limit),
# the one-stage asm kernels from 17 (PTPC) and 33 (block scales), and with a
# limit the FlyDSL rows at 1, 17 to 32 and from 513, plus the power-of-two
# buckets of the tuned tables. They are also on both sides of where the mode
# changes its tile at this shape (160 and 512 tokens) and of the 128 and 256
# tokens a schedule by powers of two would use.
_PREFIXES = (1, 2, 3, 4, 8, 16, 17, 32, 33, 64, 65, 128, 129, 160, 161, 256, 257)
_PREFIXES += (512, 513, 1024, 1025, 2048, 2049)
_ALONE = (0, 1, 31, 1000, 2303)
# Rows _stress_rows rewrites, and that the tile comparison runs alone as well.
_STRESS = tuple(range(40, 50)) + (60, 61, 62, 63)
# Rows graded against the float64 reference.
_REF_ROWS = 256
# Largest relative L2 error of a token's row. FP8 activations and the bf16
# output put the deterministic path at 0.25% to 0.55% on MI300X.
_ROW_ERR_MAX = 1e-2

_CUDA = torch.device("cuda")


def _is_block(quant):
    return quant in ("per_128x128", "per_1x128")


def _quant_blockscale_weight(w):
    """FP8 weights with one fp32 scale per 128x128 block, [E, N/128, K/128]."""
    e, n, k = w.shape
    blocks = w.view(e, n // 128, 128, k // 128, 128).permute(0, 1, 3, 2, 4)
    q, scale = aiter.pertoken_quant(
        blocks.contiguous().view(e, -1, 128 * 128), quant_dtype=dtypes.fp8
    )
    q = q.view(e, n // 128, k // 128, 128, 128).permute(0, 1, 3, 2, 4)
    return q.contiguous().view_as(w), scale.view(e, n // 128, k // 128)


_problems = {}


def _problem(quant, model_dim, inter_dim, E, topk):
    """Random weights of the layer in the layout vLLM hands over (FP8,
    preshuffled, separated gate and up rows) and _M tokens with their routing."""
    key = (quant, model_dim, inter_dim, E, topk)
    if key in _problems:
        return _problems[key]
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
        if _is_block(quant):
            q, scale = _quant_blockscale_weight(value)
            dense_scale = scale.repeat_interleave(128, 1).repeat_interleave(128, 2)
        else:
            # One scale per output channel of an expert.
            q, scale = aiter.pertoken_quant(value, quant_dtype=dtypes.fp8)
            dense_scale = scale
        p[f"{name}_qt"] = q
        p[name] = shuffle_weight(q, layout=(16, 16))
        p[f"{name}_scale"] = scale
        # What the kernels multiply with, exactly.
        p[f"{name}_ref"] = (q.double() * dense_scale.double()).cpu()
    x = torch.randn((_M, model_dim), **kw)
    router = torch.randn((_M, E), **kw)
    p["x"] = x
    p["weights"], p["ids"] = fused_topk(x, router, topk, True)
    _problems[key] = p
    return p


def _rows(p, rows):
    """A copy of the problem restricted to some tokens, for a test to change."""
    q = dict(p)
    for name in ("x", "weights", "ids"):
        q[name] = p[name][rows].clone()
    q["ref"] = {}
    return q


def _run(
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


def _bits(out):
    return out.contiguous().view(torch.int16)


def _same_bits(a, b):
    return a.shape == b.shape and torch.equal(_bits(a), _bits(b))


def _hip_requant(v, block):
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


def run_torch(
    x, w1, w2, weights, ids, block, activation, swiglu_limit, clamp_first=True
):
    """float64 CPU reference of the layer: x [T, D], dequantized w1 [E, 2*I, D]
    (gate rows, then up rows) and w2 [E, D, I], routing weights and ids
    [T, topk]; routes with id -1 are dropped.

    The clamp bounds the gate from above and the up projection on both sides
    before the activation, as the vLLM Triton path does. clamp_first=False is
    the other order for SiLU, clamp(SiLU(gate)), which the kernels must not
    match. The Gate/Up output is rounded to bf16 before the Down quantizes it,
    as the pipeline stores it.
    """
    tokens, topk = ids.shape
    inter_dim = w2.shape[2]
    if activation == ActivationType.Swiglu:
        limit = SWIGLU_DEFAULT_LIMIT if not swiglu_limit else float(swiglu_limit)
        limit = None if math.isinf(limit) else limit
    else:
        limit = normalize_swiglu_limit(swiglu_limit)

    a1 = _hip_requant(x, block)
    act = torch.zeros((tokens, topk, inter_dim), dtype=torch.float64, device="cpu")
    routes = [
        (e, *(ids == e).nonzero(as_tuple=True)) for e in ids.unique().tolist() if e >= 0
    ]
    for e, t, k in routes:
        gate, up = (a1[t] @ w1[e].t()).chunk(2, dim=-1)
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
    a2 = _hip_requant(act.view(tokens * topk, inter_dim), block).view_as(act)
    out = torch.zeros((tokens, w2.shape[1]), dtype=torch.float64, device="cpu")
    for e, t, k in routes:
        out.index_add_(0, t, weights[t, k, None] * (a2[t, k] @ w2[e].t()))
    return out


def _reference(
    p, rows=_REF_ROWS, swiglu_limit=0.0, activation=ActivationType.Silu, **kw
):
    """The first `rows` rows of the float64 reference. Every row depends on its
    own token only, so they are computed once for each limit."""
    rows = min(rows, p["x"].shape[0])
    key = (rows, swiglu_limit, activation, *sorted(kw.items()))
    if key not in p["ref"]:
        p["ref"][key] = run_torch(
            p["x"][:rows].double().cpu(),
            p["w1_ref"],
            p["w2_ref"],
            p["weights"][:rows].double().cpu(),
            p["ids"][:rows].long().cpu(),
            _is_block(p["quant"]),
            activation,
            swiglu_limit,
            **kw,
        )
    return p["ref"][key]


def _row_err(ref, out):
    """Largest relative L2 error of a token's row, over the rows both have; a
    NaN or unwritten row scores inf."""
    rows = min(ref.shape[0], out.shape[0])
    ref, out = ref[:rows], out[:rows].double().cpu()
    err = (out - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-30)
    return float(err.nan_to_num(float("inf")).max())


def _check_batch_invariant(p, out, deterministic, **kw):
    """`out` is the result of all _M tokens. The same call again, every prefix,
    single tokens and a shuffled part of the batch must give its bits."""
    for _ in range(2):
        assert _same_bits(
            _run(p, slice(None), deterministic, **kw), out
        ), "differs from call to call"
    for k in _PREFIXES:
        assert _same_bits(
            _run(p, slice(0, k), deterministic, **kw), out[:k]
        ), f"first {k} tokens differ from the same tokens in the full batch"
    for r in _ALONE:
        assert _same_bits(
            _run(p, slice(r, r + 1), deterministic, **kw), out[r : r + 1]
        ), f"token {r} alone differs from the same token in the full batch"
    order = torch.randperm(_M, generator=torch.Generator().manual_seed(0))[:777]
    order = order.to(_CUDA)
    assert _same_bits(
        _run(p, order, deterministic, **kw), out[order]
    ), "tokens in another order and batch differ from the same tokens"


def _launched_kernels(fn):
    """The result of one call and the names of the GPU kernels it launches, in
    launch order."""
    with tpf.profile(
        activities=[tpf.ProfilerActivity.CPU, tpf.ProfilerActivity.CUDA]
    ) as prof:
        result = fn()
        torch.cuda.synchronize()
    names = []
    for event in prof.events():
        if str(event.device_type).split(".")[-1] != "CUDA":
            continue
        if event.name.startswith("Mem") or event.name in names:
            continue
        names.append(event.name)
    return result, names


@_SKIP
@pytest.mark.parametrize("limit", [0.0, 5.0, 7.0])
@pytest.mark.parametrize("quant", _QUANTS)
def test_deterministic_batch_invariant(quant, limit):
    """SiLU without a clamp (0.0, as vLLM sends an unset limit) and with two
    clamps: close to the reference, and every token has the same bits alone,
    in every prefix across the dispatch thresholds and from call to call."""
    p = _problem(quant, *_SHAPE)
    kw = {"swiglu_limit": limit}
    out = _run(p, slice(None), True, **kw)
    assert out.dtype == dtypes.bf16 and out.shape == (_M, _SHAPE[0])
    assert not out.isnan().any().item(), "deterministic output contains NaN"
    err = _row_err(_reference(p, **kw), out)
    assert err <= _ROW_ERR_MAX, f"row error vs the float64 reference {err:.3%}"
    if limit:
        # The clamp is applied: without it the result is far from this output.
        unclamped = _row_err(_reference(p, swiglu_limit=0.0), out)
        assert unclamped > 4 * err, f"clamp {limit} not applied ({unclamped:.3%})"
    _check_batch_invariant(p, out, True, **kw)


@_SKIP
@pytest.mark.parametrize("limit", [0.0, 7.0])
@pytest.mark.parametrize("quant", _QUANTS)
def test_default_is_not_batch_invariant(quant, limit):
    """Negative control: the same check fails with deterministic=False."""
    p = _problem(quant, *_SHAPE)
    kw = {"swiglu_limit": limit}
    out = _run(p, slice(None), False, **kw)
    with pytest.raises(AssertionError):
        _check_batch_invariant(p, out, False, **kw)


@_SKIP
@pytest.mark.parametrize("token", [1, 8, 64, 1024])
@pytest.mark.parametrize("quant", _QUANTS)
def test_deterministic_repeated_calls(quant, token):
    """50 identical calls at top-k 8 give one output; the default does not."""
    p = _problem(quant, *_SHAPE)
    kw = {"swiglu_limit": 7.0}
    rows = slice(0, token)
    first = _run(p, rows, True, **kw).clone()
    for i in range(50):
        assert _same_bits(_run(p, rows, True, **kw), first), f"call {i + 2} differs"
    default = _run(p, rows, False, **kw).clone()
    assert not all(
        _same_bits(_run(p, rows, False, **kw), default) for _ in range(50)
    ), "the default repeated itself 50 times: the negative control lost its bite"


@_SKIP
@pytest.mark.parametrize("quant", _QUANTS)
def test_deterministic_clamp_before_silu(quant):
    """The limit clamps the gate and the up projection before SiLU, the order of
    the vLLM Triton path. At a limit of 1 the other order, clamp(SiLU(gate)),
    and no clamp are both far from the output. None, 0 and inf do not clamp,
    with the same bits."""
    p = _problem(quant, *_SHAPE)
    rows = slice(0, _REF_ROWS)
    out = _run(p, rows, True, swiglu_limit=1.0)
    err = _row_err(_reference(p, swiglu_limit=1.0), out)
    other_order = _row_err(_reference(p, swiglu_limit=1.0, clamp_first=False), out)
    unclamped = _row_err(_reference(p, swiglu_limit=0.0), out)
    assert err <= _ROW_ERR_MAX, f"row error vs clamp-then-SiLU {err:.3%}"
    assert other_order > 10 * err, f"matches SiLU-then-clamp too ({other_order:.3%})"
    assert unclamped > 10 * err, f"clamp 1 not applied ({unclamped:.3%})"

    unset = _run(p, rows, True, swiglu_limit=0.0)
    for sentinel in (None, math.inf):
        assert _same_bits(
            _run(p, rows, True, swiglu_limit=sentinel), unset
        ), f"swiglu_limit={sentinel} differs from 0.0"
    assert not _same_bits(out, unset), "a limit of 1 changed nothing"


@_SKIP
@pytest.mark.parametrize("limit", [None, 5.0])
@pytest.mark.parametrize("quant", _QUANTS)
def test_deterministic_swiglu(quant, limit):
    """SwiGLU experts: None clamps at 7 (its default), a set limit at itself."""
    p = _problem(quant, *_SHAPE)
    kw = {"swiglu_limit": limit, "activation": ActivationType.Swiglu}
    out = _run(p, slice(None), True, **kw)
    err = _row_err(_reference(p, **kw), out)
    assert err <= _ROW_ERR_MAX, f"row error vs the float64 reference {err:.3%}"
    _check_batch_invariant(p, out, True, **kw)


def _q_type(quant):
    return QuantType.per_1x128 if _is_block(quant) else QuantType.per_Token


def _stress_rows(p):
    """Rewrite the rows _STRESS of a problem to what the activation quantizers
    and the routing sum round differently if anything does: zero, one nonzero
    element, tiny and large magnitudes, constants, alternating signs, an
    outlier, half a row of zeros, and routes with zero weight or no expert.

    The large values stay moderate. The default's block-scale path reads device
    memory it did not write, and values of 1e9 left behind by these rows raised
    the row error of later default calls, which other tests grade, from 2% to
    as much as 9%; the deterministic path is not affected by what memory holds.
    """
    x, weights, ids = p["x"], p["weights"], p["ids"]
    model_dim, topk = x.shape[1], ids.shape[1]
    r = _STRESS[0]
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


def _run_on_tile(monkeypatch, block_m):
    """Make the mode try one tile height only, whatever the token count, and
    return the list that receives the config of every call from then on."""
    ran = []
    metadata = fused_moe_module._deterministic_fp8_metadata

    def recorded(*args):
        result = metadata(*args)
        ran.append(result.full_impl.config)
        return result

    monkeypatch.setattr(
        fused_moe_module, "_deterministic_fp8_tile_order", lambda *args: (block_m,)
    )
    monkeypatch.setattr(fused_moe_module, "_deterministic_fp8_metadata", recorded)
    return ran


@_SKIP
@pytest.mark.parametrize("limit", [0.0, 7.0])
@pytest.mark.parametrize(
    "quant,model_dim,inter_dim,E,topk,tiles",
    [
        # North Mini Code, and its intermediate width per GPU at TP2 and TP6.
        ("per_128x128", 2048, 768, 128, 8, (16, 32, 64)),
        ("per_Token", 2048, 768, 128, 8, (16, 32, 64)),
        ("per_128x128", 2048, 384, 128, 8, (32, 64)),
        ("per_Token", 2048, 384, 128, 8, (32, 64)),
        ("per_128x128", 2048, 128, 128, 8, (32, 64)),
        ("per_Token", 2048, 128, 128, 8, (32, 64)),
        # A wide intermediate does not fit the 64-row tile.
        ("per_128x128", 2048, 1536, 16, 4, (16, 32)),
        ("per_Token", 2048, 1536, 16, 4, (16, 32)),
        # Other hidden sizes and expert counts.
        ("per_128x128", 1024, 256, 8, 2, (16, 32, 64)),
        ("per_Token", 4096, 768, 32, 8, (16, 32, 64)),
    ],
)
def test_deterministic_tiles_same_bits(
    quant, model_dim, inter_dim, E, topk, tiles, limit, monkeypatch
):
    """The token count chooses the tile, so batch invariance rests on this: the
    same token has the same bits on every tile that runs its shape, in the full
    batch, in batches of every size around the tile heights and the schedule's
    bounds, alone, and in another order; rows of extreme values included."""
    shape = (model_dim, inter_dim, E, topk)
    assert tuple(fused_moe_module._deterministic_fp8_tiles(*shape, _q_type(quant))) == (
        tiles
    ), "the tiles that run this shape changed"
    p = _rows(_problem(quant, *shape), slice(None))
    _stress_rows(p)
    kw = {"swiglu_limit": limit}
    # The tile the schedule picks for the whole batch.
    out = _run(p, slice(None), True, **kw)
    batches = (1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 160, 161)
    batches += (255, 256, 257, 512, 513, 1025)
    order = torch.randperm(_M, generator=torch.Generator().manual_seed(1))[:777]
    order = order.to(_CUDA)
    for block_m in tiles:
        with monkeypatch.context() as patch:
            ran = _run_on_tile(patch, block_m)
            assert _same_bits(
                _run(p, slice(None), True, **kw), out
            ), f"the {block_m}-row tile differs on the full batch"
            for k in batches:
                assert _same_bits(
                    _run(p, slice(0, k), True, **kw), out[:k]
                ), f"the {block_m}-row tile differs on the first {k} tokens"
            for r in _ALONE + _STRESS:
                assert _same_bits(
                    _run(p, slice(r, r + 1), True, **kw), out[r : r + 1]
                ), f"the {block_m}-row tile differs on token {r} alone"
            assert _same_bits(
                _run(p, order, True, **kw), out[order]
            ), f"the {block_m}-row tile differs on a shuffled part of the batch"
        nk = 256 if block_m == 16 else 128
        assert set(ran) == {f"{block_m}_{nk}_{nk}_True:default:0"}, set(ran)


@_SKIP
@pytest.mark.parametrize(
    "quant,shape,expected",
    [
        # North Mini Code: 16 rows while an expert has at most 10 routes on
        # average (160 tokens), 32 rows up to 4096 routes (512 tokens), then 64.
        (
            "per_128x128",
            (2048, 768, 128, 8),
            {1: 16, 128: 16, 160: 16, 161: 32, 256: 32, 512: 32, 513: 64, 16400: 64},
        ),
        (
            "per_Token",
            (2048, 768, 128, 8),
            {1: 16, 128: 16, 160: 16, 161: 32, 256: 32, 512: 32, 513: 64, 16400: 64},
        ),
        # Its widths under tensor parallelism have no 16-row tile (they are not
        # a multiple of 256): the next tile that runs the shape takes over.
        ("per_128x128", (2048, 384, 128, 8), {1: 32, 160: 32, 512: 32, 513: 64}),
        ("per_Token", (2048, 128, 128, 8), {1: 32, 160: 32, 512: 32, 513: 64}),
        ("per_Token", (2048, 192, 128, 8), {1: 64, 161: 64, 8192: 64}),
        # Fewer experts and routes: the bounds follow the routes, not the tokens.
        ("per_Token", (2048, 768, 32, 8), {40: 16, 41: 32, 512: 32, 513: 64}),
        ("per_Token", (2048, 768, 128, 4), {320: 16, 321: 32, 1024: 32, 1025: 64}),
        # No 64-row tile: large batches stay on the 32-row one.
        ("per_128x128", (2048, 1536, 16, 4), {1: 16, 40: 16, 41: 32, 8192: 32}),
        # The 16-row tile alone.
        ("per_Token", (1024, 2304, 8, 2), {1: 16, 41: 16, 8192: 16}),
    ],
)
def test_deterministic_tile_schedule(quant, shape, expected):
    """The tile at each token count, and its fallback where a tile does not run
    the shape."""
    for tokens, block_m in expected.items():
        config = fused_moe_module._deterministic_fp8_config(
            tokens, *shape, _q_type(quant)
        )
        assert (
            config is not None and int(config.split("_")[0]) == block_m
        ), f"{tokens} tokens: {config}, expected the {block_m}-row tile"
        metadata = fused_moe_module._deterministic_fp8_metadata(
            tokens, *shape, _q_type(quant)
        )
        assert metadata.block_m == block_m and metadata.full_impl.config == config


@_SKIP
@pytest.mark.parametrize(
    "quant,model_dim,inter_dim,E,topk,tiles",
    [
        # North Mini Code's intermediate width per GPU at TP2, TP4 (PTPC only:
        # block scales need a multiple of 128) and TP6.
        ("per_128x128", 2048, 384, 128, 8, (32, 64)),
        ("per_Token", 2048, 384, 128, 8, (32, 64)),
        ("per_Token", 2048, 192, 128, 8, (64,)),
        ("per_128x128", 2048, 128, 128, 8, (32, 64)),
        ("per_Token", 2048, 128, 128, 8, (32, 64)),
        # A wide intermediate does not fit the 64-row tile, a wider one only
        # the 16-row tile.
        ("per_128x128", 2048, 1536, 16, 4, (16, 32)),
        ("per_Token", 2048, 1536, 16, 4, (16, 32)),
        ("per_128x128", 1024, 2304, 8, 2, (16,)),
        ("per_Token", 1024, 2304, 8, 2, (16,)),
    ],
)
def test_deterministic_other_shapes(quant, model_dim, inter_dim, E, topk, tiles):
    """Shapes whose tiles differ from North Mini Code's: every token has the
    same bits alone and in every prefix, across the bounds where the tile
    changes, and stays close to the reference."""
    p = _problem(quant, model_dim, inter_dim, E, topk)
    assert tuple(
        fused_moe_module._deterministic_fp8_tiles(
            model_dim, inter_dim, E, topk, _q_type(quant)
        )
    ) == (tiles)
    kw = {"swiglu_limit": 7.0}
    out = _run(p, slice(None), True, **kw)
    err = _row_err(_reference(p, **kw), out)
    assert err <= _ROW_ERR_MAX, f"row error vs the float64 reference {err:.3%}"
    _check_batch_invariant(p, out, True, **kw)


@_SKIP
@pytest.mark.parametrize("quant", _QUANTS)
def test_deterministic_large_batch(quant):
    """16,400 tokens (past the largest tuned bucket), each with the bits it has
    in the _M-token batch; no tokens give an empty result."""
    p = _problem(quant, *_SHAPE)
    kw = {"swiglu_limit": 7.0}
    out = _run(p, slice(None), True, **kw)
    rows = torch.arange(16400, device=_CUDA) % _M
    assert _same_bits(_run(p, rows, True, **kw), out[rows])
    empty = _run(p, slice(0, 0), True, **kw)
    assert empty.shape == (0, _SHAPE[0]) and empty.dtype == dtypes.bf16


@_SKIP
@pytest.mark.parametrize("M", [1, 8, 64, 300])
@pytest.mark.parametrize("quant", _QUANTS)
def test_deterministic_zero_routing_weights(quant, M):
    """Routes with zero weight do not change a token's result: half the tokens
    keep only their first route. Dropped routes (topk_ids -1) give the same
    bits as zero-weight ones."""
    p = _rows(_problem(quant, *_SHAPE), slice(0, M))
    p["weights"][::2, 1:] = 0
    kw = {"swiglu_limit": 7.0}
    out = _run(p, slice(None), True, **kw)
    err = _row_err(_reference(p, **kw), out)
    assert err <= _ROW_ERR_MAX, f"row error with zero routing weights {err:.3%}"
    for i in range(min(M, 4)):
        alone = _run(p, slice(i, i + 1), True, **kw)
        assert _same_bits(alone, out[i : i + 1]), f"token {i} alone differs"
    p["ids"][::2, 1:] = -1
    for _ in range(2):
        assert _same_bits(
            _run(p, slice(None), True, **kw), out
        ), "dropped routes differ from zero-weight routes"


@_SKIP
@pytest.mark.parametrize("capacity,local", [(2, 1), (8, 3), (300, 129)])
@pytest.mark.parametrize("quant", _QUANTS)
def test_deterministic_num_local_tokens(quant, capacity, local):
    """With num_local_tokens below the batch capacity, the local tokens match the
    same tokens run alone."""
    p = _problem(quant, *_SHAPE)
    kw = {"swiglu_limit": 7.0}
    n_local = torch.tensor([local], dtype=dtypes.i32, device=_CUDA)
    out = _run(p, slice(0, capacity), True, num_local_tokens=n_local, **kw)
    alone = _run(p, slice(0, local), True, **kw)
    assert _same_bits(out[:local], alone), "local tokens differ"


@_SKIP
@pytest.mark.parametrize("quant", _QUANTS)
def test_deterministic_output_buffer_and_dtype(quant):
    """A caller's output buffer (NaN-filled, so an unwritten element shows)
    receives the same bits, and naming the FP8 activation dtype changes nothing."""
    p = _problem(quant, *_SHAPE)
    kw = {"swiglu_limit": 7.0}
    rows = slice(0, 300)
    out = _run(p, rows, True, **kw)
    buffer = torch.full_like(out, float("nan"))
    returned = _run(p, rows, True, output=buffer, **kw)
    assert returned is buffer and _same_bits(buffer, out)
    assert _same_bits(_run(p, rows, True, quant_dtype_a=dtypes.fp8, **kw), out)


@_SKIP
@pytest.mark.parametrize("quant", _QUANTS)
def test_deterministic_scale_rank(quant):
    """The weight scales are read by position, [E, 2*I] channels (PTPC) or
    [E, N/128, K/128] blocks: a caller that passes them without the trailing
    axis, or flat per expert, gets the same bits."""
    p = _problem(quant, *_SHAPE)
    E = _SHAPE[2]
    kw = {"swiglu_limit": 7.0}
    rows = slice(0, 300)
    out = _run(p, rows, True, **kw)
    flat = dict(
        p,
        w1_scale=p["w1_scale"].reshape(E, -1),
        w2_scale=p["w2_scale"].reshape(E, -1),
    )
    assert flat["w1_scale"].shape != p["w1_scale"].shape
    assert _same_bits(_run(flat, rows, True, **kw), out)


@_SKIP
@pytest.mark.parametrize("limit", [0.0, 7.0])
@pytest.mark.parametrize("quant", _QUANTS)
def test_deterministic_runs_one_pipeline(quant, limit, monkeypatch):
    """The mode asks no tuned table and launches the same FlyDSL kernels at
    every token count, on each of its tiles: no CK kernel (the stage-2 tiles of
    #9633 among them) and no asm kernel (the stage-1 kernels of #9338 among
    them)."""
    p = _problem(quant, *_SHAPE)
    tiles = {1: 16, 160: 16, 161: 32, 512: 32, 513: 64, _M: 64}
    for token, block_m in tiles.items():
        metadata = fused_moe_module._deterministic_fp8_metadata(
            token, *_SHAPE, _q_type(quant)
        )
        assert metadata.stage1 is None and metadata.stage2 is None
        assert not metadata.run_1stage and metadata.ksplit == 0
        assert metadata.block_m == block_m
        nk = 256 if block_m == 16 else 128
        assert metadata.full_impl.config == f"{block_m}_{nk}_{nk}_True:default:0"

    kw = {"swiglu_limit": limit}
    out = _run(p, slice(None), True, **kw)

    def no_tuned_dispatch(*args, **kwargs):
        raise AssertionError("the tuned dispatch was consulted")

    monkeypatch.setattr(fused_moe_module, "get_2stage_cfgs", no_tuned_dispatch)
    # The default does consult it, so the patch bites.
    with pytest.raises(AssertionError, match="tuned dispatch"):
        _run(p, slice(0, 8), False, **kw)

    # The first profile of a process has been seen without a call's first
    # launches (the sort, the quantizer and Gate/Up); this one is not read.
    _launched_kernels(functools.partial(_run, p, slice(0, 1), True, **kw))
    pipelines = set()
    for token in (1, 3, 16, 17, 33, 64, 160, 161, 257, 512, 513, 1024, _M):
        result, names = _launched_kernels(
            functools.partial(_run, p, slice(0, token), True, **kw)
        )
        assert _same_bits(result, out[:token])
        text = " ".join(names)
        assert "ck::" not in text and "fmoe_" not in text, names
        assert "moe_ck2stages" not in text and "blockscale" not in text.lower(), names
        # Sorting and the activation quantizer are shared with the default.
        shared = ("moe_sorting", "scaled_quant")
        pipelines.add(tuple(n for n in names if not any(s in n for s in shared)))
    assert pipelines == {
        (
            "moe_2stage_gateup_prefill_1x4_0",
            "moe_2stage_down_prefill_1x4_0",
            "sorted_sum_kernel_0",
        )
    }, pipelines


@_SKIP
@pytest.mark.parametrize("quant", _QUANTS)
def test_default_does_not_reach_deterministic_code(quant, monkeypatch):
    """deterministic=False never enters the deterministic selection."""
    p = _problem(quant, *_SHAPE)

    def unreachable(*args, **kwargs):
        raise AssertionError("the deterministic selection ran with the mode off")

    for name in (
        "_check_deterministic_fp8_supported",
        "_deterministic_fp8_metadata",
        "_deterministic_fp8_config",
        "_deterministic_fp8_tiles",
        "_deterministic_fp8_tile_order",
    ):
        monkeypatch.setattr(fused_moe_module, name, unreachable)
    for token, limit in itertools.product((1, 17, 64, 600), (0.0, 7.0)):
        out = _run(p, slice(0, token), False, swiglu_limit=limit)
        err = _row_err(_reference(p, swiglu_limit=limit), out)
        # The default's one-stage asm kernels reach 3.7% on MI300X.
        assert err <= 6e-2, f"default, {token} tokens, limit {limit}: {err:.3%}"
    with pytest.raises(AssertionError, match="mode off"):
        _run(p, slice(0, 8), True)


@_SKIP
def test_deterministic_rejects_unsupported(monkeypatch):
    """Calls the deterministic path cannot run raise instead of running a path
    whose results would depend on the batch."""
    E, topk = 8, 2
    p = _rows(_problem("per_Token", 1024, 256, E, topk), slice(0, 8))

    def call(in_dtype=dtypes.bf16, quant="per_Token", **kw):
        q = dict(p, quant=quant, x=p["x"].to(in_dtype))
        return _run(q, slice(None), True, **kw)

    assert call().shape == (8, 1024)
    cases = (
        ("SiLU or SwiGLU only", {"activation": ActivationType.Gelu}),
        ("activation dtype", {"quant_dtype_a": dtypes.bf16}),
        ("stage-2 activation dtype", {"quant_dtype_a2": dtypes.bf16}),
        ("bf16 only", {"in_dtype": dtypes.fp16}),
        ("separated only", {"gate_mode": GateMode.INTERLEAVE.value}),
        ("not both preshuffled", {"w2": p["w2_qt"]}),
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
        # 8 tokens of this shape run the 16-row tile.
        (r"block_size_M=32 \(uses 16 at 8 tokens", {"block_size_M": 32}),
    )
    for match, kw in cases:
        with pytest.raises(NotImplementedError, match=match):
            call(**kw)
    assert _same_bits(call(block_size_M=16), call())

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
    q = _rows(_problem("per_Token", 1152, 256, E, topk), slice(0, 8))
    with pytest.raises(NotImplementedError, match="no tile of the gfx942"):
        _run(q, slice(None), True)

    monkeypatch.setattr(fused_moe_module, "get_gfx_runtime", lambda: "gfx950")
    with pytest.raises(NotImplementedError, match=r"FP8 weights on .* \(gfx942 only"):
        call()


# Replays of a captured call in one timed round, and rounds.
_REPLAYS = 20
_ROUNDS = 5


def _capture(fn):
    """One call of fn captured in a CUDA graph (after the calls that compile
    and cache its kernels), and the tensor each replay writes its result to."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    return graph, out


def _replay_us(graph):
    """Time of one replay of a captured call: _REPLAYS replays between two
    synchronizes, so the host waits for the device once."""
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(_REPLAYS):
        graph.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / _REPLAYS * 1e6


@benchmark()
def test_fused_moe_fp8(token, model_dim, inter_dim, E, topk, quant, swiglu_limit):
    """GPU time of the default and the deterministic path (SiLU), each graded
    against the float64 reference.

    `us` is the time of one replay of the call captured in a CUDA graph: what
    the GPU spends on the call's kernels, from the first launch to the last
    result, without the Python and launch time of the call, which a server
    that replays a graph does not pay either and which is most of a single
    call's wall time at small token counts. It is the median of _ROUNDS
    rounds of _REPLAYS replays; the two paths take turns, so that load on the
    host and the device meets both alike. `kernels us` is run_perftest's
    profiler time on the device, the kernels alone, without the gaps between
    them.
    """
    full = _problem(quant, model_dim, inter_dim, E, topk)
    p = _rows(full, torch.arange(token, device=_CUDA) % _M)
    ref = _reference(full, min(token, _REF_ROWS), swiglu_limit=swiglu_limit)
    candidates = {"default": False, "deterministic": True}

    # Gate/up and down projections; FP8 weights of the experts the tokens use,
    # bf16 activations in and out.
    flops = 2 * token * topk * 3 * model_dim * inter_dim
    used = p["ids"].unique().numel()
    nbytes = used * 3 * model_dim * inter_dim + 2 * (2 * token * model_dim)

    graphs = {
        name: _capture(
            functools.partial(_run, p, slice(None), deterministic, swiglu_limit)
        )
        for name, deterministic in candidates.items()
    }
    replay = {name: [] for name in candidates}
    for _ in range(_ROUNDS):
        for name, (graph, _) in graphs.items():
            replay[name].append(_replay_us(graph))

    ret = {"gfx": get_gfx_runtime()}
    for name, deterministic in candidates.items():
        # One copy of the arguments: rotating copies of every expert's weights
        # would not fit, and the weights exceed the caches anyway.
        out, kernels_us = run_perftest(
            _run,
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
        # The default's one-stage asm kernels reach 3.7% on MI300X.
        bound = _ROW_ERR_MAX if deterministic else 6e-2
        replayed = graphs[name][1]
        if deterministic:
            assert _same_bits(replayed, out), f"{name}, token={token}: replay differs"
        # Both the call and the replay of its graph are graded.
        err = max(_row_err(ref, out), _row_err(ref, replayed))
        assert err <= bound, f"{name}, token={token}: row error {err:.3%}"
        ret[f"{name} err"] = err
    return ret


test_fused_moe_fp8.__test__ = False


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "fused_moe(deterministic=True) with FP8 weights unsupported on %s; "
            "skipping",
            get_gfx_runtime(),
        )
        return 0

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="fused_moe(deterministic=True) for FP8 MoE: checks and latency",
    )
    parser.add_argument(
        "-t",
        "--token",
        type=int,
        nargs="*",
        default=[1, 8, 128, 256, 1024, 8192],
        help="""Tokens.
    e.g.: -t 1 256""",
    )
    parser.add_argument(
        "-s",
        "--shape",
        type=dtypes.str2tuple,
        nargs="*",
        default=[_SHAPE],
        help="""model_dim, inter_dim, experts, topk (North Mini Code).
    e.g.: -s 2048,768,128,8""",
    )
    parser.add_argument(
        "-q",
        "--quant",
        type=str,
        choices=_QUANTS,
        nargs="*",
        default=list(_QUANTS),
        help="""FP8 weight scheme.
    e.g.: -q per_Token""",
    )
    parser.add_argument(
        "-l",
        "--limit",
        type=float,
        nargs="*",
        default=[0.0, 7.0],
        help="""swiglu_limit; 0 is unset, as vLLM sends it.
    e.g.: -l 0 7""",
    )
    args = parser.parse_args()

    aiter.logger.info("fused_moe FP8 deterministic: running correctness checks...")
    status = pytest.main([__file__, "-q", "-p", "no:cacheprovider"])
    if status != pytest.ExitCode.OK:
        aiter.logger.error(
            "fused_moe FP8 deterministic: checks failed (pytest exit %s); "
            "skipping perf sweep",
            int(status),
        )
        return 1

    for quant in args.quant:
        df = []
        for (model_dim, inter_dim, E, topk), limit, token in itertools.product(
            args.shape, args.limit, args.token
        ):
            df.append(
                test_fused_moe_fp8(token, model_dim, inter_dim, E, topk, quant, limit)
            )
        df = pd.DataFrame(df)
        aiter.logger.info(
            "fused_moe FP8 deterministic summary, %s (markdown):\n%s",
            quant,
            df.to_markdown(index=False),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
