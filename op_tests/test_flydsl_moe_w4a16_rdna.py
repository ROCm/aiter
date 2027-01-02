# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""W4A16 MoE on the gfx11 FlyDSL WMMA kernels against a dequantized torch
reference.

The sweep covers the three routing paths: the row and fused-reduce kernels
(up to ROW_PATH_MAX_TOKENS tokens; fewer on gfx1150 at intermediate sizes
above 512), the grouped GEMM with a separate top-k sum, and
GEMM1 with SiLU-and-multiply in its epilogue or as a separate activation.
Further cases cover routes without an expert (id -1) and shapes whose operands
do not fit the LDS of the row or fused-reduce kernels. The workspace starts out
as NaN, so rows the op does not write show up.

The top-k weighted sum and the expert GEMM (row and grouped routing, with
and without the fused SiLU-and-multiply) are also tested and timed alone,
each with its own summary table. TB/s counts the packed weights only.
"""

import argparse
import itertools

import pandas as pd
import torch
import torch.nn.functional as F

from aiter import ActivationType, QuantType, dtypes, logger
from aiter.fused_moe import fused_moe, resolve_activation_dtype
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.moe_common import GateMode
from aiter.ops.flydsl.moe_w4a16_rdna import (
    BLOCK_M,
    ROW_PATH_MAX_TOKENS,
    TILE_N,
    _arches,
    _flydsl_rdna_moe,
    _moe_path,
    _packed_i32,
    _row_path_max_tokens,
    flydsl_rdna_moe_gemm,
    flydsl_rdna_moe_gemm_reduce,
    flydsl_rdna_moe_supported,
    gate_up_tile_order,
    moe_align_block_size_rows,
    pack_w4a16_weights,
    pad_expert_stride,
    topk_weighted_sum,
)
from aiter.ops.shuffle import shuffle_weight_a16wi4_gfx11
from aiter.test_common import benchmark, checkAllclose, run_perftest

# Elements allowed outside the tolerance, for rounding outliers. A count, not
# a fraction, so one wrong tile column (16 elements) is caught at any size.
MAX_MISMATCHED_ELEMENTS = 4

# (hidden, intermediate, experts, top_k) of the MoE layers of
# Qwen3.5/3.6-35B-A3B, Qwen3-30B-A3B and Gemma-4-26B-A4B.
MODEL_SHAPES = [
    (2048, 512, 256, 8),
    (2048, 768, 128, 8),
    (2816, 704, 128, 8),
]

# (hidden, intermediate, experts, top_k, group_size) off the default dispatch:
# GEMM1 of the row kernel needs 68 KiB of LDS (grouped path at 1 token), the
# fused-reduce kernel 128 KiB (row GEMM2 + topk_weighted_sum), and top_k above
# MAX_REDUCE_ROWS, an odd top_k and top_k = 1.
EDGE_SHAPES = [
    (2048, 2048, 8, 8, 2048),
    (2048, 8192, 8, 8, 128),
    (2048, 512, 16, 10, 128),
    (2048, 512, 16, 3, 128),
    (2048, 512, 16, 1, 128),
]


def quantize(n_out, n_in, num_experts, group_size, zero_points, device):
    """Random unsigned int4 weights; returns ``(q, scale, zp, dequant)``."""
    shape = (num_experts, n_out, n_in)
    # int8 and broadcast groups: the largest model shape has 512 Mi weights.
    q = torch.randint(0, 16, shape, dtype=torch.int8, device=device)
    groups = (num_experts, n_out, n_in // group_size)
    scale = torch.rand(groups, dtype=torch.float32, device=device) * 0.02 + 0.001
    scale = scale.to(dtypes.bf16)
    if zero_points:
        zp = torch.randint(0, 16, groups, dtype=torch.int8, device=device)
    else:
        zp = torch.full(groups, 8, dtype=torch.int8, device=device)
    dequant = q.view(*groups, group_size).float()
    dequant -= zp.float().unsqueeze(-1)
    dequant *= scale.float().unsqueeze(-1)
    return q, scale, (zp if zero_points else None), dequant.view(shape)


def run_torch(x, d1, d2, topk_weights, topk_ids, round_gate_up, round_down):
    """Reference in f32. ``round_gate_up`` / ``round_down`` round the GEMM1 and
    per-expert GEMM2 outputs to the activation dtype, where the op stores them."""

    def rounded(t, enable):
        return t.to(x.dtype).float() if enable else t

    out = torch.zeros((x.size(0), d2.size(1)), dtype=torch.float32, device=x.device)
    for e in topk_ids.unique().tolist():
        if e < 0:
            continue
        token, slot = (topk_ids == e).nonzero(as_tuple=True)
        gate_up = rounded(x[token].float() @ d1[e].T, round_gate_up)
        gate, up = gate_up.chunk(2, dim=-1)
        act = (F.silu(gate) * up).to(x.dtype).float()
        down = rounded(act @ d2[e].T, round_down)
        out.index_add_(0, token, down * topk_weights[token, slot, None])
    return out


@benchmark()
def test_flydsl_moe_w4a16_rdna(
    tokens,
    hidden,
    inter,
    experts,
    top_k,
    group_size,
    zero_points,
    fused_silu,
    dtype,
    invalid_routes=False,
    padded=True,
):
    device = "cuda"
    torch.manual_seed(0)
    q1, s1, zp1, d1 = quantize(
        2 * inter, hidden, experts, group_size, zero_points, device
    )
    q2, s2, zp2, d2 = quantize(hidden, inter, experts, group_size, zero_points, device)
    if fused_silu:
        order = gate_up_tile_order(2 * inter, device)
        q1, s1 = q1[:, order], s1[:, order]
        zp1 = None if zp1 is None else zp1[:, order]
    pad = pad_expert_stride if padded else (lambda t: t)
    w1, c1 = map(pad, pack_w4a16_weights(q1, s1, zp1))
    w2, c2 = map(pad, pack_w4a16_weights(q2, s2, zp2))

    x = torch.randn((tokens, hidden), dtype=dtype, device=device)
    logits = torch.randn((tokens, experts), dtype=torch.float32, device=device)
    topk_weights, topk_ids = torch.softmax(logits, dim=-1).topk(top_k)
    topk_ids = topk_ids.to(torch.int32)
    if invalid_routes:
        # As in an engine warm-up: all routes of token 0 and, with more than
        # one route, the last route of every token have no expert; their
        # weights stay nonzero.
        if top_k > 1:
            topk_ids[:, -1] = -1
        topk_ids[0] = -1
    path = _moe_path(tokens, hidden, inter, top_k, group_size, topk_weights.dtype)
    # The top-k-sum kernel sums the experts in f32.
    ref = run_torch(
        x,
        d1,
        d2,
        topk_weights,
        topk_ids,
        round_gate_up=not fused_silu,
        round_down=path != "reduce",
    )

    def silu_and_mul(out, gate_up):
        gate, up = gate_up.float().chunk(2, dim=-1)
        out.copy_(F.silu(gate) * up)

    # NaN, so rows the op does not write fail the finite check.
    out = torch.full((tokens, hidden), torch.nan, dtype=dtype, device=device)
    # Exactly the size the call needs: GEMM1's output only without fused SiLU.
    gemm1 = 0 if fused_silu else 2 * inter
    workspace = torch.full(
        (tokens * top_k * (gemm1 + inter + hidden),),
        torch.nan,
        dtype=dtype,
        device=device,
    )
    _, us = run_perftest(
        _flydsl_rdna_moe,
        out,
        x,
        w1,
        c1,
        w2,
        c2,
        topk_weights,
        topk_ids,
        workspace,
        group_size,
        experts,
        inter,
        None if fused_silu else silu_and_mul,
        zero_points,
        zero_points,
    )

    # Only the weights routed to are read.
    routed = min(int((topk_ids >= 0).sum()), experts)
    weight_bytes = routed * 3 * hidden * inter // 2
    flops = 2 * tokens * top_k * 3 * hidden * inter
    # The mismatch allowance is for rounding; rows the op misses stay NaN.
    assert out.isfinite().all(), "flydsl_rdna_moe: non-finite output"
    err = checkAllclose(
        ref,
        out.to(dtypes.fp32),
        rtol=2e-2,
        atol=2e-2 * ref.std().item(),
        msg="flydsl_rdna_moe",
    )
    bad = round(err * out.numel())
    assert (
        bad <= MAX_MISMATCHED_ELEMENTS
    ), f"flydsl_rdna_moe: {bad} elements outside rtol/atol"
    return {
        "gfx": get_gfx_runtime(),
        "path": path,
        "flydsl_rdna us": us,
        "flydsl_rdna TFLOPS": flops / us / 1e6,
        "flydsl_rdna TB/s": weight_bytes / us / 1e6,
        "flydsl_rdna err": err,
    }


def symmetric_weights(n_out, n_in, experts, group_size, gate_up):
    """Symmetric int4 weights packed for ``fused_moe`` on gfx11, from the
    inputs a caller has: signed values and ``[E, K // group, N]`` scales.
    Returns ``(w, scale, dequant)``."""
    q, s, _, d = quantize(n_out, n_in, experts, group_size, False, "cuda")
    w, c = shuffle_weight_a16wi4_gfx11(
        (q - 8).to(torch.int8).view(dtypes.i4x2), s.transpose(1, 2), gate_up
    )
    return w, c, d


@benchmark()
def test_fused_moe_a16wi4_gfx11(
    tokens, hidden, inter, experts, top_k, group_size, dtype, invalid_routes=False
):
    """``aiter.fused_moe`` with symmetric int4 weights on gfx11 against the
    dequantized reference, and bit-identical to the kernels called directly."""
    torch.manual_seed(0)
    w1, c1, d1 = symmetric_weights(2 * inter, hidden, experts, group_size, True)
    w2, c2, d2 = symmetric_weights(hidden, inter, experts, group_size, False)
    x = torch.randn((tokens, hidden), dtype=dtype, device="cuda")
    logits = torch.randn((tokens, experts), dtype=torch.float32, device="cuda")
    topk_weights, topk_ids = torch.softmax(logits, dim=-1).topk(top_k)
    topk_ids = topk_ids.to(torch.int32)
    if invalid_routes:
        # Padded rows: no expert for any route of the last token, nor for the
        # last route of token 0.
        topk_ids[-1] = -1
        topk_ids[0, -1] = -1
    quant_type = {32: QuantType.per_1x32, 128: QuantType.per_1x128}[group_size]
    path = _moe_path(tokens, hidden, inter, top_k, group_size, topk_weights.dtype)
    ref = run_torch(
        x,
        d1,
        d2,
        topk_weights,
        topk_ids,
        round_gate_up=False,
        round_down=path != "reduce",
    )
    out = torch.full((tokens, hidden), torch.nan, dtype=dtype, device="cuda")
    _, us = run_perftest(
        fused_moe,
        x,
        w1,
        w2,
        topk_weights,
        topk_ids,
        quant_type=quant_type,
        w1_scale=c1,
        w2_scale=c2,
        output=out,
    )
    assert out.isfinite().all(), "fused_moe a16wi4: non-finite output"
    err = checkAllclose(
        ref,
        out.to(dtypes.fp32),
        rtol=2e-2,
        atol=2e-2 * ref.std().item(),
        msg="fused_moe a16wi4 gfx11",
    )
    bad = round(err * out.numel())
    assert bad <= MAX_MISMATCHED_ELEMENTS, f"fused_moe a16wi4: {bad} elements off"
    direct = torch.empty_like(out)
    workspace = torch.empty(
        tokens * top_k * (inter + hidden), dtype=dtype, device="cuda"
    )
    _flydsl_rdna_moe(
        direct,
        x,
        _packed_i32(w1, hidden),
        c1,
        _packed_i32(w2, inter),
        c2,
        topk_weights,
        topk_ids,
        workspace,
        group_size,
        experts,
        inter,
        None,
        False,
        False,
    )
    assert torch.equal(
        out, direct
    ), "fused_moe differs from the kernels called directly"
    routed = min(int(topk_ids[topk_ids >= 0].unique().numel()), experts)
    return {
        "gfx": get_gfx_runtime(),
        "path": path,
        "fused_moe us": us,
        "fused_moe TB/s": routed * 3 * hidden * inter // 2 / us / 1e6,
        "fused_moe err": err,
    }


def check_fused_moe_declines():
    """``fused_moe`` refuses gfx11 a16wi4 calls it cannot run, by name, and
    weights not packed by ``shuffle_weight_a16wi4_gfx11``."""
    hidden, inter, experts, top_k = 256, 128, 4, 2
    w1, c1, _ = symmetric_weights(2 * inter, hidden, experts, 32, True)
    w2, c2, _ = symmetric_weights(hidden, inter, experts, 32, False)
    x = torch.randn((2, hidden), dtype=dtypes.bf16, device="cuda")
    ids = torch.zeros((2, top_k), dtype=torch.int32, device="cuda")
    weights = torch.ones((2, top_k), dtype=torch.float32, device="cuda")
    args = (x, w1, w2, weights, ids)
    kw = {"quant_type": QuantType.per_1x32, "w1_scale": c1, "w2_scale": c2}
    bias = torch.zeros((experts, 2 * inter), dtype=torch.float32, device="cuda")
    calls = (
        ("activation ActivationType.Gelu", {"activation": ActivationType.Gelu}),
        ("gate_mode", {"gate_mode": GateMode.INTERLEAVE.value}),
        ("doweight_stage1", {"doweight_stage1": True}),
        (
            "expert_mask",
            {"expert_mask": torch.ones(experts, dtype=torch.int32, device="cuda")},
        ),
        ("bias1 / bias2", {"bias1": bias}),
        ("swiglu_limit", {"swiglu_limit": 7.0}),
        ("block_size_M=32", {"block_size_M": 32}),
        ("torch.float16 output from torch.bfloat16", {"dtype": dtypes.fp16}),
        ("quant_dtype_a / quant_dtype_a2", {"quant_dtype_a": dtypes.fp8}),
        ("missing w1_scale", {"w1_scale": None}),
        ("deterministic", {"deterministic": True}),
        ("hidden_pad / intermediate_pad", {"hidden_pad": 64}),
        ("num_local_tokens", {"num_local_tokens": ids.new_tensor([2])}),
        ("a1_scale / a2_scale", {"a1_scale": weights}),
    )
    for msg, extra in calls:
        try:
            fused_moe(*args, **{**kw, **extra})
        except NotImplementedError as e:
            assert msg in str(e), e
        else:
            raise AssertionError(f"fused_moe accepted: {msg}")
    # Weights without the layout tag (a copy drops it), group 32 weights in a
    # group 128 call, w1 packed as w2, too few top-k ids, and an output on
    # the input.
    untagged = w1.view(torch.int8).view(dtypes.i4x2)
    w1_no_gate_up, c1_no_gate_up, _ = symmetric_weights(
        2 * inter, hidden, experts, 32, False
    )
    for msg, err, a, k in (
        (
            "must come from shuffle_weight_a16wi4_gfx11",
            ValueError,
            (x, untagged, w2, weights, ids),
            kw,
        ),
        ("with group 128", ValueError, args, {**kw, "quant_type": QuantType.per_1x128}),
        (
            "gate_up True for w1",
            ValueError,
            (x, w1_no_gate_up, w2, weights, ids),
            {**kw, "w1_scale": c1_no_gate_up},
        ),
        ("top-k ids", ValueError, (x, w1, w2, weights[:1], ids[:1]), kw),
        ("overlap", RuntimeError, args, {**kw, "output": x}),
    ):
        try:
            fused_moe(*a, **k)
        except err as e:
            assert msg in str(e), e
        else:
            raise AssertionError(f"fused_moe accepted: {msg}")
    # The defaults the a16wi4 contract spells out are accepted, and so is the
    # activation dtype resolve_activation_dtype reports for the call.
    fused_moe(*args, **kw, block_size_M=BLOCK_M, splitk=0, dtype=dtypes.bf16)
    for act in (dtypes.bf16, dtypes.fp16):
        for qt in (QuantType.per_1x32, QuantType.per_1x128):
            q_dtype_a = resolve_activation_dtype(qt, w1.dtype, hidden_dtype=act)
            assert q_dtype_a == act, (qt, act, q_dtype_a)
        fused_moe(x.to(act), *args[1:], **kw, quant_dtype_a=q_dtype_a)


def check_packed_weights_copy():
    """Copies into packed weights are refused: the ``[E, N, K // 2]`` view
    covers fewer bytes than the padded tiles, so a copy would leave part of
    the weights stale. A byte view of it refuses too."""
    torch.manual_seed(3)
    w, _, _ = symmetric_weights(256, 256, 4, 32, True)
    other, _, _ = symmetric_weights(256, 256, 4, 32, True)
    for dst, src in ((w, other), (w.view(torch.uint8), other.view(torch.uint8))):
        m = torch.nn.Module()
        m.register_buffer("w", dst)
        try:
            m.load_state_dict({"w": src})
        except RuntimeError as e:
            # This torch has no int4 copy_ at all; the byte view hits the
            # overlap check every torch has.
            assert dst.dtype != torch.uint8 or "memory location" in str(e), e
        else:
            raise AssertionError(f"copy into packed {dst.dtype} weights accepted")


def check_fused_moe_chunks():
    """Calls past the 32-bit offset limit run in chunks: with the limit just
    above the row path, 20 tokens (two without experts) run as two grouped
    chunks and a row chunk into ``output`` and still match the reference."""
    import aiter.ops.flydsl.moe_w4a16_rdna as rdna

    hidden, inter, experts, top_k, group = *MODEL_SHAPES[1], 128
    torch.manual_seed(2)
    w1, c1, d1 = symmetric_weights(2 * inter, hidden, experts, group, True)
    w2, c2, d2 = symmetric_weights(hidden, inter, experts, group, False)
    x = torch.randn((20, hidden), dtype=dtypes.bf16, device="cuda")
    logits = torch.randn((20, experts), device="cuda")
    weights, ids = torch.softmax(logits, dim=-1).topk(top_k)
    ids = ids.to(torch.int32)
    ids[9] = ids[19] = -1
    ref = run_torch(x, d1, d2, weights, ids, round_gate_up=False, round_down=False)
    out = torch.full_like(x, torch.nan)
    size = ROW_PATH_MAX_TOKENS + 1
    limit, moe = rdna._max_chunk_tokens, rdna._flydsl_rdna_moe
    chunks = []
    rdna._max_chunk_tokens = lambda *args: size
    rdna._flydsl_rdna_moe = lambda o, *args: chunks.append(o.size(0)) or moe(o, *args)
    try:
        fused_moe(
            x,
            w1,
            w2,
            weights,
            ids,
            quant_type=QuantType.per_1x128,
            w1_scale=c1,
            w2_scale=c2,
            output=out,
        )
    finally:
        rdna._max_chunk_tokens, rdna._flydsl_rdna_moe = limit, moe
    assert chunks == [size, size, 20 - 2 * size], chunks
    assert out.isfinite().all(), "fused_moe in chunks: rows left unwritten"
    err = checkAllclose(
        ref, out.float(), rtol=2e-2, atol=2e-2 * ref.std().item(), msg="chunks"
    )
    bad = round(err * out.numel())
    assert bad <= MAX_MISMATCHED_ELEMENTS, f"fused_moe in chunks: {bad} elements off"
    # Called directly, chunks may write into their own input but not into a
    # later chunk's: an output one row past the input is refused.
    call = (w1, w2, c1, c2, weights, ids, group)
    rdna._max_chunk_tokens = lambda *args: size
    try:
        aliased = x.clone()
        rdna.fused_moe_a16wi4_gfx11(aliased, *call, output=aliased)
        assert torch.equal(aliased, out), "output aliasing x changed the result"
        buf = torch.empty((21, hidden), dtype=x.dtype, device="cuda")
        buf[:-1] = x
        try:
            rdna.fused_moe_a16wi4_gfx11(buf[:-1], *call, output=buf[1:])
        except ValueError as e:
            assert "must be hidden_states or not overlap" in str(e), e
        else:
            raise AssertionError("accepted an output one row past hidden_states")
    finally:
        rdna._max_chunk_tokens = limit


def check_rejects_raw_pointer_misuse():
    """Layouts the kernels cannot index are refused before a launch."""
    hidden, inter, experts, top_k, group = 256, 128, 4, 2, 32
    q1, s1, _, _ = quantize(2 * inter, hidden, experts, group, False, "cuda")
    q2, s2, _, _ = quantize(hidden, inter, experts, group, False, "cuda")
    order = gate_up_tile_order(2 * inter, "cuda")
    w1, c1 = pack_w4a16_weights(q1[:, order], s1[:, order], None)
    w2, c2 = pack_w4a16_weights(q2, s2, None)
    x = torch.randn((2, hidden), dtype=dtypes.bf16, device="cuda")
    ids = torch.zeros((2, top_k), dtype=torch.int32, device="cuda")
    weights = torch.ones((2, top_k), dtype=torch.float32, device="cuda")
    out = torch.empty((2, hidden), dtype=dtypes.bf16, device="cuda")
    ws = torch.empty(2 * top_k * (3 * inter + hidden), dtype=dtypes.bf16, device="cuda")
    args = (w1, c1, w2, c2, weights, ids, ws, group, experts, inter, None)
    args += (False, False)
    strided = torch.randn((2, 2 * hidden), dtype=x.dtype, device="cuda")[:, :hidden]
    # Contiguous, 8 B past a 16 B boundary.
    misaligned = torch.empty(4 + out.numel(), dtype=out.dtype, device="cuda")
    misaligned = misaligned[4:].view(out.shape)
    misaligned_ws = torch.empty(4 + ws.numel(), dtype=ws.dtype, device="cuda")[4:]
    misaligned_x = torch.empty(4 + x.numel(), dtype=x.dtype, device="cuda")
    misaligned_x = misaligned_x[4:].view(x.shape).copy_(x)
    cases = (
        ("contiguous", out, strided, ws),
        ("one device", out, x.cpu(), ws),
        ("output dtype", out, x.half(), ws.half()),
        ("workspace dtype", out.half(), x.half(), ws),
        ("shape", out[:, :TILE_N].contiguous(), x, ws),
        ("w1/w2_pairs required", out, x, ws),
        ("16 B aligned", misaligned, x, ws),
        ("16 B aligned", out, x, misaligned_ws),
        ("x must be 16 B aligned", out, misaligned_x, ws),
        # Fused SiLU needs (inter + hidden) per routed row.
        ("workspace too small", out, x, ws[: 2 * top_k * (inter + hidden) - 1]),
    )
    for msg, bad_out, bad_x, bad_ws in cases:
        bad_args = args[:6] + (bad_ws,) + args[7:]
        if msg.endswith("required"):
            bad_args = bad_args[:-2]
        try:
            _flydsl_rdna_moe(bad_out, bad_x, *bad_args)
        except ValueError as e:
            assert msg in str(e), e
        else:
            raise AssertionError(f"flydsl_rdna_moe accepted: {msg}")
    # No tokens: nothing to launch.
    _flydsl_rdna_moe(out[:0], x[:0], *args[:4], weights[:0], ids[:0], *args[6:])
    # The other public entry points.
    gate_up = torch.empty((2 * top_k, 2 * inter), dtype=x.dtype, device="cuda")
    odd = torch.zeros((experts, c1[0].numel() + 1), dtype=c1.dtype, device="cuda")
    odd = odd[:, : c1[0].numel()].view(c1.shape)
    # Weights read in 16 B vectors: a pointer and an expert stride 4 B off.
    w1_off = torch.zeros(1 + w1.numel(), dtype=w1.dtype, device="cuda")
    w1_off = w1_off[1:].view(w1.shape).copy_(w1)
    w1_stride = torch.zeros((experts, w1[0].numel() + 1), dtype=w1.dtype, device="cuda")
    w1_stride = w1_stride[:, : w1[0].numel()].view(w1.shape).copy_(w1)

    def gemm1(w=w1, c=c1, x=x):
        return flydsl_rdna_moe_gemm(
            gate_up, x, w, c, None, ids.view(-1), None, top_k, group, coef_pairs=False
        )

    # An output that overlaps x: blocks would write rows others still read.
    ov = torch.zeros(256 + gate_up.numel(), dtype=x.dtype, device="cuda")
    calls = (
        (
            "x_row_div",
            lambda: flydsl_rdna_moe_gemm(
                gate_up, x, w1, c1, None, ids.view(-1), None, 0, group, coef_pairs=False
            ),
        ),
        ("must be 4 B aligned", lambda: gemm1(c=odd)),
        ("must be 16 B aligned", lambda: gemm1(w=w1_off)),
        ("must be 16 B aligned", lambda: gemm1(w=w1_stride)),
        ("x must be 16 B aligned", lambda: gemm1(x=misaligned_x)),
        ("one output row", lambda: topk_weighted_sum(out[:1], gate_up, weights)),
        ("16 B multiples", lambda: topk_weighted_sum(out[:, :252], gate_up, weights)),
        ("16 B multiples", lambda: topk_weighted_sum(misaligned, gate_up, weights)),
        (
            "must be int32",
            lambda: topk_weighted_sum(out, gate_up, weights, ids.long()),
        ),
        (
            "int32 or int64",
            lambda: _flydsl_rdna_moe(out, x, *args[:5], ids.float(), *args[6:]),
        ),
        (
            "overlap the inputs",
            lambda: flydsl_rdna_moe_gemm(
                ov[256 : 256 + gate_up.numel()].view(gate_up.shape),
                ov[: x.numel()].view(x.shape),
                w1,
                c1,
                None,
                ids.view(-1),
                None,
                top_k,
                group,
                coef_pairs=False,
            ),
        ),
        ("scale shape", lambda: pack_w4a16_weights(q2, s2.transpose(1, 2), None)),
        (
            "overflows float16",
            lambda: pack_w4a16_weights(q2, torch.full_like(s2, 4096.0), None),
        ),
    )
    for msg, call in calls:
        try:
            call()
        except ValueError as e:
            assert msg in str(e), e
        else:
            raise AssertionError(f"accepted: {msg}")
    # _flydsl_rdna_moe: an output on the routing weights races; an output
    # that is x is fine (GEMM1 has read x before anything writes it).
    # The output starts 16 B aligned at the buffer and covers the weights.
    shared = torch.ones(8 + hidden, dtype=torch.float32, device="cuda")
    on_weights = shared[:hidden].view(dtypes.bf16).view(2, hidden)
    try:
        _flydsl_rdna_moe(
            on_weights,
            x,
            *args[:4],
            shared[4 : 4 + 2 * top_k].view(2, top_k),
            *args[5:],
        )
    except ValueError as e:
        assert "overlap the inputs" in str(e), e
    else:
        raise AssertionError("accepted an output that overlaps topk_weights")
    expected = torch.empty_like(x)
    _flydsl_rdna_moe(expected, x, *args)
    aliased = x.clone()
    _flydsl_rdna_moe(aliased, aliased, *args)
    assert torch.equal(aliased, expected), "output aliasing x changed the result"
    # Valid calls: tensors by keyword, and no rows (nothing to launch).
    topk_weighted_sum(out=out, rows=gate_up, topk_weights=weights)
    flydsl_rdna_moe_gemm(
        gate_up[:0],
        x,
        w1,
        c1,
        None,
        ids.view(-1)[:0],
        None,
        top_k,
        group,
        coef_pairs=False,
    )


@benchmark()
def test_topk_weighted_sum(tokens, cols, pad, top_k, dtype, with_ids):
    """topk_weighted_sum against an f32 torch sum. With ids, one route per
    token has no expert (at a random position), a NaN row and an inf weight:
    it must add nothing, and the sum must be bit-exact (fp16: except where the
    f32 sum is an exact f16 tie). ``pad`` pads the row strides of out and rows;
    the padding must stay untouched."""
    torch.manual_seed(0)
    ids = torch.randint(0, 16, (tokens, top_k), dtype=torch.int32, device="cuda")
    if with_ids:
        drop = torch.randint(0, top_k, (tokens,), device="cuda")
        ids[torch.arange(tokens, device="cuda"), drop] = -1
    valid = (ids >= 0)[..., None]
    weights = torch.rand((tokens, top_k), device="cuda").where(valid[..., 0], torch.inf)
    rows = torch.randn((tokens, top_k, cols + pad), dtype=dtype, device="cuda")
    rows = rows.where(valid, torch.nan)
    rows2d = rows.view(tokens * top_k, cols + pad)[:, :cols]
    ref = rows[..., :cols].float().where(valid, 0)
    ref = (ref * weights[..., None].where(valid, 0)).sum(1)
    buf = torch.full((tokens, cols + pad), torch.nan, dtype=dtype, device="cuda")
    _, us = run_perftest(
        topk_weighted_sum, buf[:, :cols], rows2d, weights, ids if with_ids else None
    )
    out = buf[:, :cols]
    assert out.isfinite().all(), "topk_weighted_sum: non-finite output"
    assert buf[:, cols:].isnan().all(), "topk_weighted_sum wrote past cols"
    err = checkAllclose(
        ref.to(dtype).to(dtypes.fp32),
        out.to(dtypes.fp32),
        rtol=1e-2,
        atol=1e-2,
        msg="topk_weighted_sum",
    )
    assert err == 0, f"topk_weighted_sum: {err:.4%} outside rtol/atol"
    if with_ids:
        # Bit-exact: each product is rounded, then added in route order (no
        # fma), like the Triton sum this replaced.
        exact = torch.zeros((tokens, cols), device="cuda")
        for k in range(top_k):
            p = rows[:, k, :cols].float() * weights[:, k, None]
            exact = exact + p.where(valid[:, k], 0.0)
        ex = exact.to(dtype)
        same = out == ex
        if dtype == dtypes.fp16:
            # FlyDSL 0.5.5 fuses the last add with the f16 convert
            # (v_fma_mixlo_f16) and rounds once, so an f32 sum that is an
            # exact f16 tie may round to the other neighbour.
            same |= out.float() + ex.float() == 2 * exact
        assert same.all(), "top-k sum not bit-exact"
    flops = 2 * tokens * top_k * cols
    nbytes = tokens * (top_k + 1) * cols * out.element_size()
    return {
        "gfx": get_gfx_runtime(),
        "flydsl us": us,
        "flydsl TFLOPS": flops / us / 1e6,
        "flydsl TB/s": nbytes / us / 1e6,
        "flydsl err": err,
    }


@benchmark()
def test_flydsl_moe_gemm(
    tokens, route, silu_mul, zero_points, group_size, padded, dtype
):
    """flydsl_rdna_moe_gemm alone, with row and grouped routing, with and
    without the fused SiLU-and-multiply of GEMM1, against the dequantized
    product: in the full op GEMM2 and the top-k sum average a wrong GEMM1
    tile down to a few elements."""
    hidden, n, experts, top_k = 2048, 1536, 16, 8
    torch.manual_seed(1)
    q, s, zp, d = quantize(n, hidden, experts, group_size, zero_points, "cuda")
    if silu_mul:
        order = gate_up_tile_order(n, "cuda")
        q, s = q[:, order], s[:, order]
        zp = None if zp is None else zp[:, order]
    pad = pad_expert_stride if padded else (lambda t: t)
    w, c = map(pad, pack_w4a16_weights(q, s, zp))
    x = torch.randn((tokens, hidden), dtype=dtype, device="cuda")
    ids = torch.randint(0, experts, (tokens * top_k,), device="cuda").int()
    full = torch.empty((tokens * top_k, n), device="cuda")
    for e in ids.unique().tolist():
        rows = (ids == e).nonzero()[:, 0]
        full[rows] = x[rows // top_k].float() @ d[e].T
    if silu_mul:
        # ``d`` is in the original column order, so this is the op's output.
        gate, up = full.chunk(2, dim=-1)
        full = F.silu(gate) * up
    ref = full.to(dtype).float()
    if route == "row":
        routing = (None, ids, None)
    else:
        routing = moe_align_block_size_rows(ids, BLOCK_M, experts)
    out = torch.full(ref.shape, torch.nan, dtype=dtype, device="cuda")
    _, us = run_perftest(
        flydsl_rdna_moe_gemm,
        out,
        x,
        w,
        c,
        *routing,
        top_k,
        group_size,
        silu_mul=silu_mul,
        coef_pairs=zero_points,
    )
    assert out.isfinite().all(), "flydsl_rdna_moe_gemm: rows left unwritten"
    err = checkAllclose(
        ref,
        out.to(dtypes.fp32),
        rtol=2e-2,
        atol=2e-2 * ref.std().item(),
        msg="flydsl_rdna_moe_gemm",
    )
    bad = round(err * out.numel())
    assert (
        bad <= MAX_MISMATCHED_ELEMENTS
    ), f"flydsl_rdna_moe_gemm: {bad} elements outside rtol/atol"
    routed = int(ids.unique().numel())
    flops = 2 * tokens * top_k * n * hidden
    nbytes = routed * n * hidden // 2
    return {
        "gfx": get_gfx_runtime(),
        "flydsl us": us,
        "flydsl TFLOPS": flops / us / 1e6,
        "flydsl TB/s": nbytes / us / 1e6,
        "flydsl err": err,
    }


def check_zero_weights_cancel():
    """Weights with q == zp are zero. With x = 1 every partial sum is exact,
    so the row, grouped and fused-reduce kernels must return exactly 0 for any
    scale and zero point, in bf16 and fp16."""
    experts, n, k, group = 4, 128, 2048, 128
    zp = torch.randint(0, 16, (experts, n, k // group), device="cuda")
    scale = torch.rand((experts, n, k // group), device="cuda") * 0.03 + 0.001
    w, c = pack_w4a16_weights(zp.repeat_interleave(group, 2), scale.bfloat16(), zp)
    ids = torch.arange(experts, dtype=torch.int32, device="cuda")
    for dtype in (dtypes.bf16, dtypes.fp16):
        x = torch.ones((experts, k), dtype=dtype, device="cuda")
        outs = []
        out = torch.full((experts, n), torch.nan, dtype=dtype, device="cuda")
        flydsl_rdna_moe_gemm(out, x, w, c, None, ids, None, 1, group, coef_pairs=True)
        outs.append(out)
        route = moe_align_block_size_rows(ids, BLOCK_M, experts)
        out = torch.full((experts, n), torch.nan, dtype=dtype, device="cuda")
        flydsl_rdna_moe_gemm(out, x, w, c, *route, 1, group, coef_pairs=True)
        outs.append(out)
        out = torch.full((1, n), torch.nan, dtype=dtype, device="cuda")
        weights = torch.ones((1, experts), dtype=torch.float32, device="cuda")
        flydsl_rdna_moe_gemm_reduce(out, x, w, c, ids, weights, group, True)
        outs.append(out)
        for path, out in zip(("row", "grouped", "fused reduce"), outs):
            err = out.float().abs().max().item()
            assert err == 0, f"q == zp weights give {err}, not 0 ({path}, {dtype})"


def summarize(name, rows):
    logger.info(
        "%s summary (markdown):\n%s", name, pd.DataFrame(rows).to_markdown(index=False)
    )


def main():
    if not flydsl_rdna_moe_supported():
        gfx, target = _arches()
        logger.warning(
            "RDNA FlyDSL MoE unsupported (device %s, FlyDSL target %s); skipping",
            gfx,
            target,
        )
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="W4A16 MoE on the gfx11 FlyDSL kernels",
    )
    parser.add_argument(
        "-d",
        "--dtype",
        type=dtypes.str2Dtype,
        nargs="+",
        default=[dtypes.bf16, dtypes.fp16],
    )
    parser.add_argument(
        "-t",
        "--tokens",
        type=int,
        nargs="+",
        default=[1, 2, 5, 6, 7, ROW_PATH_MAX_TOKENS, ROW_PATH_MAX_TOKENS + 1, 64, 512],
    )
    parser.add_argument("-g", "--group_size", type=int, nargs="+", default=[32, 128])
    parser.add_argument(
        "-z", "--zero_points", type=dtypes.str2bool, nargs="+", default=[False, True]
    )
    parser.add_argument(
        "-f", "--fused_silu", type=dtypes.str2bool, nargs="+", default=[True, False]
    )
    args = parser.parse_args()
    check_rejects_raw_pointer_misuse()
    check_zero_weights_cancel()
    # fused_moe routes a16wi4 on gfx11 to these kernels.
    check_fused_moe_declines()
    check_fused_moe_chunks()
    check_packed_weights_copy()
    for dtype in args.dtype:
        rows = [
            test_fused_moe_a16wi4_gfx11(tokens, *shape, group, dtype)
            for shape, tokens, group in itertools.product(
                MODEL_SHAPES, args.tokens, args.group_size
            )
            if shape[0] % group == 0 and shape[1] % group == 0
        ]
        # Padded rows (expert id -1), on both sides of the row/grouped boundary.
        rows += [
            test_fused_moe_a16wi4_gfx11(tokens, *MODEL_SHAPES[1], group, dtype, True)
            for tokens, group in itertools.product(
                (1, 6, 7, ROW_PATH_MAX_TOKENS, ROW_PATH_MAX_TOKENS + 1, 64),
                args.group_size,
            )
        ]
        summarize(f"fused_moe a16wi4 {dtype}", rows)

    for dtype in args.dtype:
        summarize(
            f"topk_weighted_sum {dtype}",
            [
                test_topk_weighted_sum(tokens, cols, pad, 8, dtype, with_ids)
                for tokens, (cols, pad), with_ids in itertools.product(
                    # Not a multiple of the 256-column blocks, and a single
                    # partial block with padded row strides.
                    (7, 512),
                    ((2056, 0), (136, 8)),
                    (True, False),
                )
            ],
        )
        summarize(
            f"flydsl_rdna_moe_gemm {dtype}",
            [
                test_flydsl_moe_gemm(tokens, route, silu, zp, group, padded, dtype)
                for tokens, route, silu, (zp, group, padded) in itertools.product(
                    (2, 64),
                    ("row", "grouped"),
                    (False, True),
                    # Zero points at group 32; scales only at group 128 with
                    # padded expert strides.
                    ((True, 32, False), (False, 128, True)),
                )
            ],
        )
        rows = [
            test_flydsl_moe_w4a16_rdna(
                tokens, *shape, group_size, zero_points, fused_silu, dtype
            )
            for shape, tokens, group_size, zero_points, fused_silu in itertools.product(
                MODEL_SHAPES,
                args.tokens,
                args.group_size,
                args.zero_points,
                args.fused_silu,
            )
            # Both GEMMs need K to be a multiple of the group size.
            if shape[0] % group_size == 0 and shape[1] % group_size == 0
        ]
        # The row/grouped boundary where it is not at ROW_PATH_MAX_TOKENS
        # (gfx1150 at intermediate sizes above 512).
        rows += [
            test_flydsl_moe_w4a16_rdna(tokens, *shape, 32, zp, True, dtype)
            for shape in MODEL_SHAPES
            for tokens in sorted(
                {_row_path_max_tokens(shape[1]), _row_path_max_tokens(shape[1]) + 1}
                - {ROW_PATH_MAX_TOKENS, ROW_PATH_MAX_TOKENS + 1}
            )
            for zp in (False, True)
        ]
        # Routes of id -1 (with zero points), the edge shapes (also with zero
        # points and a separate activation) and weights without the padded
        # expert stride.
        rows += [
            test_flydsl_moe_w4a16_rdna(
                tokens, *shape, group, invalid, fused_silu, dtype, invalid, padded
            )
            for (*shape, group), tokens, fused_silu, invalid, padded in (
                list(
                    itertools.product(
                        [(*MODEL_SHAPES[0], 128)],
                        [1, ROW_PATH_MAX_TOKENS, ROW_PATH_MAX_TOKENS + 1, 64],
                        [True, False],
                        [True],
                        [True],
                    )
                )
                + list(
                    itertools.product(
                        EDGE_SHAPES, [1, 64], [True, False], [False, True], [True]
                    )
                )
                + list(
                    itertools.product(
                        [(*MODEL_SHAPES[0], 128)], [1, 64], [True], [False], [False]
                    )
                )
            )
        ]
        summarize(f"flydsl_rdna_moe {dtype}", rows)


if __name__ == "__main__":
    main()
