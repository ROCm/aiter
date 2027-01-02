# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Fused norm/RoPE/attention/cast: dense references, cache modes and replay.

Direct execution runs contract/replay regressions before the correctness
and performance sweep. For example: -b 1 128 -H 64 --topk 512 --modes unprepared.
"""

import argparse
import itertools
import math
from unittest import TestCase
from unittest.mock import patch

import pandas as pd
import torch

import aiter
from aiter import (
    FusedAttentionTailPlan,
    dtypes,
)
from aiter import (
    fused_norm_rope_attn_rope_cast as public_v41,
)
from aiter import (
    fused_norm_rope_attn_rope_cast_bf16 as public_bf16,
)
from aiter.jit.utils.chip_info import get_gfx_runtime_for_device
from aiter.ops.fused_norm_rope_attn_rope_cast import (
    _fused_norm_rope_attn_rope_cast_bf16_fwd as fused_norm_rope_attn_rope_cast_fwd,
)
from aiter.ops.fused_norm_rope_attn_rope_cast import (
    _fused_norm_rope_attn_rope_cast_fwd as fused_v41_fwd,
)
from aiter.test_common import benchmark, checkAllclose, run_perftest

SUPPORTED_GFX = ["gfx950"]  # The fused FP8 MFMA kernels target gfx950 only.


def _with_statistics(api, native_name, args, kwargs, *, allocate=False):
    kwargs = dict(kwargs)
    q = args[0] if args else kwargs["q"]
    statistics = {name: kwargs.pop(name, None) for name in ("max_logits", "lse")}
    if allocate:
        statistics = {
            name: (
                torch.empty(q.shape[:2], device=q.device, dtype=torch.float32)
                if value is None
                else value
            )
            for name, value in statistics.items()
        }
    kwargs["lse"] = statistics["lse"]
    native = api.__globals__[native_name]
    statistics_index = 16 if native_name == "_fused_norm_rope_attn_rope_cast_fwd" else 9

    def invoke(*native_args):
        native_args = list(native_args)
        native_args[statistics_index : statistics_index + 2] = (
            statistics["max_logits"],
            statistics["lse"],
        )
        return native(*native_args)

    with patch.dict(api.__globals__, {native_name: invoke}):
        output = api(*args, **kwargs)
    return *output[:2], statistics["max_logits"], statistics["lse"]


def fused_v41(*args, **kwargs):
    return _with_statistics(
        public_v41, "_fused_norm_rope_attn_rope_cast_fwd", args, kwargs
    )


def fused_norm_rope_attn_rope_cast_bf16(*args, **kwargs):
    return _with_statistics(
        public_bf16,
        "_fused_norm_rope_attn_rope_cast_bf16_fwd",
        args,
        kwargs,
        allocate=True,
    )


def _raises(expected, match=None):
    case = TestCase()
    if match is None:
        return case.assertRaises(expected)
    return case.assertRaisesRegex(expected, match)


def quantize_fp8(x):
    groups = x.float().reshape(-1, 16, 32)
    exponent = (groups.abs().amax(-1).clamp_min(1e-30) / 448).log2().ceil()
    scale = torch.exp2(exponent)
    values = (groups / scale[..., None]).to(torch.float8_e4m3fn).reshape(-1, 512)
    return values, (exponent + 127).to(torch.uint8)


def pack_rows(values, scales):
    return torch.cat((values.view(torch.uint8), scales), dim=-1).contiguous()


def csr(rows, dtype, garbage):
    counts = [len(row) for row in rows]
    ptr = torch.tensor([0, *counts], device="cuda", dtype=torch.int32).cumsum(
        0, dtype=torch.int32
    )
    ids = torch.full((sum(counts) + 71,), garbage, device="cuda", dtype=dtype)
    if sum(counts):
        ids[: sum(counts)] = torch.cat(rows).to(dtype)
    return ids, ptr


def rotate(x, cos, sin, positions, inverse=False):
    result = x.float().clone()
    pairs = x.float()[..., -64:].reshape(x.shape[0], x.shape[1], 32, 2)
    c = cos[positions.long()].float()[:, None, :]
    s = sin[positions.long()].float()[:, None, :] * (-1 if inverse else 1)
    result[..., -64:] = torch.stack(
        (pairs[..., 0] * c - pairs[..., 1] * s, pairs[..., 0] * s + pairs[..., 1] * c),
        -1,
    ).flatten(-2)
    return result


def dequantize(out, scales):
    t, groups, _ = out.shape
    return (out.float() * scales.float().repeat_interleave(32, -1)).reshape(
        t, groups * 8, 512
    )


def _check_output(actual, expected):
    assert float((actual - expected).norm() / expected.norm().clamp_min(1e-30)) < 0.035


def _assert_quantized_output(out, expected):
    groups = expected.float().reshape(-1, 16, 32)
    mantissa, exponent = torch.frexp(groups.abs().amax(-1).clamp_min(1e-8) / 448)
    exponent = exponent - (mantissa == 0.5).int()
    scales = (exponent + 127).to(torch.uint8)
    values = (groups * torch.exp2(-exponent.float())[..., None]).to(torch.float8_e4m3fn)
    torch.testing.assert_close(
        out[1].view(torch.uint8), scales.reshape_as(out[1]), rtol=0, atol=0
    )
    torch.testing.assert_close(
        out[0].float(), values.reshape_as(out[0]).float(), rtol=0, atol=0
    )


def check_output_quantization(heads, tokens, splits, raw):
    channels = torch.arange(512, device="cuda")
    pattern = torch.tensor([448, 224, -448, -224, 64, 32, -64, -32], device="cuda")
    values = (
        pattern[channels % 8] * torch.exp2((channels // 32 % 9 - 4).float())
    ).bfloat16()[None]
    packed = pack_rows(*quantize_fp8(values))
    q = torch.zeros(tokens, heads, 512, device="cuda", dtype=torch.bfloat16)
    coefficients = torch.tensor(
        [0, 0.5, 1, 1.0078125, -0.5, -1], device="cuda", dtype=torch.bfloat16
    )
    cosine = coefficients[torch.arange(96, device="cuda").reshape(3, 32) % 6]
    sine = coefficients[(torch.arange(96, device="cuda").reshape(3, 32) + 2) % 6]
    positions = torch.arange(tokens, device="cuda", dtype=torch.int32) % 3
    prefix = torch.full((tokens * 512,), -1, device="cuda", dtype=torch.int32)
    extend = torch.full((tokens * 128,), -1, device="cuda", dtype=torch.int32)
    prefix[:tokens] = 0
    extend[:tokens] = 0
    ptr = torch.arange(tokens + 1, device="cuda", dtype=torch.int32)
    out = fused_v41(
        q=q,
        unified_kv=packed[:, :512].view(torch.float8_e4m3fn),
        unified_kv_scale=packed[:, 512:],
        kv_indices_prefix=prefix,
        kv_indptr_prefix=ptr,
        kv=packed[:, :512].view(torch.float8_e4m3fn),
        kv_scale=packed[:, 512:],
        kv_indices_extend=extend,
        kv_indptr_extend=ptr,
        cos=cosine,
        sin=sine,
        positions=positions,
        q_is_rotated=not raw,
        num_splits=splits,
    )
    expected = rotate(
        values[None].expand(tokens, heads, 512), cosine, sine, positions, inverse=True
    )
    _assert_quantized_output(out, expected)


def simple_inputs(tokens=1, heads=64):
    q = torch.zeros(tokens, heads, 512, device="cuda", dtype=torch.bfloat16)
    pool = torch.ones(1, 512, device="cuda", dtype=torch.bfloat16)
    ids = torch.zeros(tokens, device="cuda", dtype=torch.int32)
    ptr = torch.arange(tokens + 1, device="cuda", dtype=torch.int32)
    cos = torch.ones(1, 32, device="cuda", dtype=torch.bfloat16)
    return [
        q,
        pool,
        ids,
        ptr,
        cos,
        torch.zeros_like(cos),
        torch.zeros(tokens, device="cuda", dtype=torch.int32),
    ]


def dense_bf16_reference(q, decoded, rows, cos, sin, pos, sink, extra=None, erows=None):
    ys, ms, ls = [], [], []
    for t, ids in enumerate(rows):
        kv = decoded[ids.long()]
        if extra is not None:
            kv = torch.cat((kv, extra[erows[t].long()]))
        if not len(kv):
            ys.append(torch.zeros_like(q[t], dtype=torch.float32))
            ms.append(torch.full((q.shape[1],), -torch.inf, device="cuda"))
            ls.append(torch.full((q.shape[1],), torch.inf, device="cuda"))
            continue
        logits = q[t].float() @ kv.float().T * 512**-0.5
        ms.append(logits.max(-1).values)
        ls.append(logits.logsumexp(-1))
        p = torch.cat((logits, sink[:, None]), -1).softmax(-1)[:, : len(kv)]
        ys.append(p @ kv.float())
    return (
        rotate(torch.stack(ys).bfloat16(), cos, sin, pos, True),
        torch.stack(ms),
        torch.stack(ls),
    )


def make_bf16_inputs(heads, seed=711):
    torch.manual_seed(seed + heads)
    n = 1280
    # Group scales deliberately span six powers of two; uniform scales hide lane errors.
    gain = torch.exp2(
        torch.arange(16, device="cuda").float() % 7 - 3
    ).repeat_interleave(32)
    kv = (torch.randn(n, 512, device="cuda") * 0.2 * gain).bfloat16()
    values, codes = quantize_fp8(kv)
    decoded = (
        values.float() * torch.exp2(codes.float() - 127).repeat_interleave(32, -1)
    ).bfloat16()
    counts = [0, 1, 31, 32, 33, 65, 129, 1153]
    rows = []
    for count in counts:
        ix = torch.randperm(n, device="cuda")[:count].int()
        if count > 1:
            ix[::37] = -1
            ix[32:64] = n + 7
        rows.append(ix)
    ids, ptr = csr(rows, torch.int32, n + 7)
    kw = {}
    pool = decoded
    q = (
        torch.randn(len(counts), heads, 512, device="cuda") * 0.2 * gain.flip(0)
    ).bfloat16()
    angle = torch.randn(16, 32, device="cuda")
    cos, sin = angle.cos().bfloat16(), angle.sin().bfloat16()
    pos = torch.arange(len(counts), device="cuda", dtype=torch.int32)
    sink = torch.linspace(-3, 3, heads, device="cuda")
    sink[::11] = -torch.inf
    return (q, pool, ids, ptr, cos, sin, pos), kw, rows, decoded, sink


def dense_fp8_qk_reference(q, kv, rows, cos, sin, pos, sink, raw_q):
    rq = rotate(q, cos, sin, pos).bfloat16() if raw_q else q
    q8, qs = quantize_fp8(rq)
    qref = (
        q8.float() * torch.exp2(qs.float() - 127).repeat_interleave(32, -1)
    ).reshape_as(q)
    results = []
    maxima = []
    lses = []
    for t, ix in enumerate(rows):
        valid = ix[(ix >= 0) & (ix < kv.shape[0])].long()
        if not len(valid):
            results.append(torch.zeros_like(q[t], dtype=torch.float32))
            maxima.append(torch.full((q.shape[1],), -torch.inf, device=q.device))
            lses.append(torch.full((q.shape[1],), torch.inf, device=q.device))
            continue
        selected = kv[valid].float()
        logits = qref[t] @ selected.T * 512**-0.5
        maxima.append(logits.max(-1).values)
        lses.append(logits.logsumexp(-1))
        p = torch.cat((logits, sink[:, None]), -1).softmax(-1)[:, : len(valid)]
        results.append(p @ selected)
    return (
        rotate(torch.stack(results).bfloat16(), cos, sin, pos, True),
        torch.stack(maxima),
        torch.stack(lses),
    )


# Legacy cache and dispatch.


def check_invalid_metadata(bad):
    args = simple_inputs()
    kw = {}
    if bad == "q_dtype":
        args[0] = args[0].float()
    elif bad == "q_stride":
        args[0] = torch.empty(1, 64, 1024, device="cuda", dtype=torch.bfloat16)[
            ..., ::2
        ]
    elif bad == "q_alignment":
        args[0] = torch.empty(args[0].numel() + 1, device="cuda", dtype=torch.bfloat16)[
            1:
        ].view_as(args[0])
    elif bad == "pool_alignment":
        args[1] = torch.ones(513, device="cuda", dtype=torch.bfloat16)[1:].view(1, 512)
    elif bad == "positions_dtype":
        args[-1] = args[-1].float()
    elif bad == "csr_dtype":
        args[3] = args[3].long()
    elif bad == "missing_extend":
        kw["extend_kv"] = args[0][0]
    elif bad == "output_shape":
        kw["out"] = torch.empty(1, 64, 512, device="cuda", dtype=torch.float8_e4m3fn)
    elif bad == "scale":
        kw["softmax_scale"] = float("nan")
    with _raises((ValueError, RuntimeError)):
        fused_norm_rope_attn_rope_cast_bf16(*args, **kw)


def check_zero_tokens():
    out = fused_norm_rope_attn_rope_cast_bf16(*simple_inputs(0))
    assert all(x.numel() == 0 for x in out)


def check_nondefault_stream_and_buffers():
    args = simple_inputs(5)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        out = fused_norm_rope_attn_rope_cast_bf16(*args)
        again = fused_norm_rope_attn_rope_cast_bf16(
            *args, out=out[0], out_scale=out[1], max_logits=out[2], lse=out[3]
        )
        assert all(x is y for x, y in zip(out, again))
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(
        dequantize(*out[:2]), torch.ones_like(args[0]).float(), rtol=0, atol=0
    )


# BF16 cache.


def check_bf16_dense(q_norm, heads, raw, singleton):
    torch.manual_seed(16100 + heads)
    kv = torch.randn(1201, 512, device="cuda", dtype=torch.bfloat16) * 0.25
    rows, clean = ([], [])
    for n in [0, 1, 31, 32, 33, 65, 127, 1153]:
        ids = torch.randperm(len(kv), device="cuda")[:n].int()
        j = torch.arange(n, device="cuda")
        ids[(j >= 32) & (j < 64)] = -1
        if n > 2:
            ids[-2] = 2**31 - 1
            ids[-1] = len(kv) - 1
        rows.append(ids)
        clean.append(ids[(ids >= 0) & (ids < len(kv))])
    ids, ptr = csr(rows, torch.int32, 2**31 - 1)
    q = torch.randn(8, heads, 512, device="cuda", dtype=torch.bfloat16) * 0.25
    angle = torch.randn(64, 32, device="cuda")
    cos, sin = (angle.cos().bfloat16(), angle.sin().bfloat16())
    pos = torch.arange(8, device="cuda", dtype=torch.int32) * 7
    sink = torch.linspace(-3, 3, heads, device="cuda")
    sink[::11] = -torch.inf
    norm_eps = 0.03125
    normalized = (
        (
            q.float()
            * torch.rsqrt(q.float().square().mean(-1, keepdim=True) + norm_eps)
        ).bfloat16()
        if q_norm
        else q
    )
    qr = rotate(normalized, cos, sin, pos).bfloat16() if raw else q
    expected, maxima, lses = dense_bf16_reference(qr, kv, clean, cos, sin, pos, sink)
    out = fused_norm_rope_attn_rope_cast_bf16(
        q,
        kv[:, None] if singleton else kv,
        ids,
        ptr,
        cos,
        sin,
        pos,
        attn_sink=sink,
        q_is_rotated=not raw,
        q_norm=q_norm,
        norm_eps=norm_eps,
    )
    _check_output(dequantize(*out[:2]), expected)
    torch.testing.assert_close(out[2], maxima, rtol=0.0001, atol=3e-05)
    torch.testing.assert_close(out[3], lses, rtol=0.0001, atol=3e-05)
    assert float((dequantize(*out[:2]) - expected).norm() / expected.norm()) < 0.035


def check_bf16_stream_replay(heads, tokens):
    kv = (
        torch.arange(1, 34, device="cuda", dtype=torch.bfloat16)[:, None]
        .expand(-1, 512)
        .contiguous()
    )
    quant_values, quant_codes = quantize_fp8(kv)
    quant_reference = quant_values.float() * torch.exp2(
        quant_codes.int().float() - 127
    ).repeat_interleave(32, -1)
    q = torch.zeros(tokens, heads, 512, device="cuda", dtype=torch.bfloat16)
    ids = torch.arange(tokens, device="cuda", dtype=torch.int32) % len(kv)
    ptr = torch.arange(tokens + 1, device="cuda", dtype=torch.int32)
    cos = torch.ones(1, 32, device="cuda", dtype=torch.bfloat16)
    sin = torch.zeros_like(cos)
    pos = torch.zeros(tokens, device="cuda", dtype=torch.int32)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        out = fused_norm_rope_attn_rope_cast_bf16(
            q, kv, ids, ptr, cos, sin, pos, q_is_rotated=False
        )
        if not tokens:
            assert all(x.numel() == 0 for x in out)
            return
        buffers = dict(zip(("out", "out_scale", "max_logits", "lse"), out))
        expected = [x.clone() for x in out]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            fused_norm_rope_attn_rope_cast_bf16(
                q, kv, ids, ptr, cos, sin, pos, q_is_rotated=False, **buffers
            )
        for _ in range(3):
            for x in out:
                x.view(torch.uint8).fill_(255)
            graph.replay()
            for x, y in zip(out, expected):
                torch.testing.assert_close(
                    x.view(torch.uint8), y.view(torch.uint8), rtol=0, atol=0
                )
        if tokens:
            reference = quant_reference[ids.long()][:, None].expand_as(q)
            torch.testing.assert_close(dequantize(*out[:2]), reference, rtol=0, atol=0)
        assert torch.count_nonzero(out[2]) == torch.count_nonzero(out[3]) == 0
    torch.cuda.current_stream().wait_stream(stream)


def check_bf16_contract(bad):
    q = torch.zeros(2, 64, 512, device="cuda", dtype=torch.bfloat16)
    kv = torch.ones(3, 512, device="cuda", dtype=torch.bfloat16)
    ids = torch.tensor([0, 2], device="cuda", dtype=torch.int32)
    ptr = torch.arange(3, device="cuda", dtype=torch.int32)
    cos = torch.ones(1, 32, device="cuda", dtype=torch.bfloat16)
    sin = torch.zeros_like(cos)
    pos = torch.zeros(2, device="cuda", dtype=torch.int32)
    kw = {}
    if bad == "dtype":
        kv = kv.float()
    elif bad == "shape":
        kv = kv.view(3, 2, 256)
    elif bad == "strides":
        kv = torch.ones(3, 1024, device="cuda", dtype=torch.bfloat16)[:, ::2]
    elif bad == "indices":
        ids = ids.long()
    elif bad == "empty_cache":
        out = fused_norm_rope_attn_rope_cast_bf16(q, kv[:0], ids, ptr, cos, sin, pos)
        assert torch.count_nonzero(out[0].view(torch.uint8)) == 0
        assert torch.isneginf(out[2]).all() and torch.isposinf(out[3]).all()
        return
    with _raises((ValueError, RuntimeError)):
        fused_norm_rope_attn_rope_cast_bf16(q, kv, ids, ptr, cos, sin, pos, **kw)


def _bf16_buffer_inputs():
    kwargs = dict(
        zip(
            ("q", "kv", "indices", "indptr", "cos", "sin", "positions"),
            simple_inputs(),
        )
    )
    kwargs.update(
        extend_kv=torch.ones_like(kwargs["kv"]),
        extend=kwargs["indices"].clone(),
        extend_indptr=kwargs["indptr"].clone(),
        attn_sink=torch.zeros(64, device="cuda"),
        out=torch.empty(1, 8, 4096, device="cuda", dtype=torch.float8_e4m3fn),
        out_scale=torch.empty(1, 8, 128, device="cuda", dtype=torch.float8_e8m0fnu),
        max_logits=torch.empty(1, 64, device="cuda"),
        lse=torch.empty(1, 64, device="cuda"),
    )
    return kwargs


def check_bf16_buffer_overlap(output, other, offset):
    kwargs = _bf16_buffer_inputs()
    left, right = kwargs[output], kwargs[other]
    left_bytes = left.numel() * left.element_size()
    right_bytes = right.numel() * right.element_size()
    storage = torch.empty(
        max(left_bytes, offset + right_bytes), device="cuda", dtype=torch.uint8
    )
    kwargs[output] = storage[:left_bytes].view(left.dtype).view(left.shape)
    kwargs[other] = (
        storage[offset : offset + right_bytes].view(right.dtype).view(right.shape)
    )
    kwargs[other].copy_(right)
    with _raises(RuntimeError, match="outputs must not overlap"):
        fused_norm_rope_attn_rope_cast_bf16(**kwargs)


def check_bf16_nonoverlapping_views():
    kwargs = _bf16_buffer_inputs()
    expected = [x.clone() for x in fused_norm_rope_attn_rope_cast_bf16(**kwargs)]
    sizes = [x.numel() * x.element_size() for x in kwargs.values()]
    storage = torch.empty(
        sum((size + 15) // 16 * 16 for size in sizes),
        device="cuda",
        dtype=torch.uint8,
    )
    offset = 0
    for name, value in kwargs.items():
        size = value.numel() * value.element_size()
        view = storage[offset : offset + size].view(value.dtype).view(value.shape)
        view.copy_(value)
        kwargs[name] = view
        offset += (size + 15) // 16 * 16
    actual = fused_norm_rope_attn_rope_cast_bf16(**kwargs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fused_norm_rope_attn_rope_cast_bf16(**kwargs)
    for _ in range(2):
        for x in actual:
            x.view(torch.uint8).fill_(255)
        graph.replay()
        for x, ref in zip(actual, expected):
            torch.testing.assert_close(
                x.view(torch.uint8), ref.view(torch.uint8), rtol=0, atol=0
            )


# Two-source FP8 QK.


# Prefill integration.


# Optional Q RMSNorm.


def check_norm_contract(direct, bad):
    args = simple_inputs()
    kw = {"q_norm": True, "q_is_rotated": False}
    if bad == "rotated":
        kw["q_is_rotated"] = True
    else:
        kw["norm_eps"] = {
            "zero": 0,
            "negative": -1,
            "nan": float("nan"),
            "infinity": float("inf"),
            "underflow": 1e-40,
        }[bad]
    with _raises((ValueError, RuntimeError), match="q_norm|norm_eps"):
        if direct:
            q = args[0]
            outputs = [
                torch.empty((1, 8, 4096), device=q.device, dtype=torch.float8_e4m3fn),
                torch.empty((1, 8, 128), device=q.device, dtype=torch.float8_e8m0fnu),
                torch.empty((1, 64), device=q.device),
                torch.empty((1, 64), device=q.device),
            ]
            fused_norm_rope_attn_rope_cast_fwd(
                *args, *outputs, None, None, None, None, 512 ** (-0.5), **kw
            )
        else:
            fused_norm_rope_attn_rope_cast_bf16(*args, **kw)


def check_norm_zero_q(tokens):
    args = simple_inputs(tokens)
    out = fused_norm_rope_attn_rope_cast_bf16(*args, q_norm=True, q_is_rotated=False)
    assert all(torch.isfinite(x.float()).all() for x in out)
    assert torch.count_nonzero(out[2]) == torch.count_nonzero(out[3]) == 0


def check_norm_recomputed_on_graph_replay():

    args, kw, rows, kv, sink = make_bf16_inputs(128)
    q, pool, _, _, cos, sin, pos = args
    rows = [
        (torch.arange(1153, device=q.device) * 17 + i) % len(kv)
        for i in range(len(rows))
    ]
    ids, ptr = csr(rows, torch.int32, -1)
    args = (q, pool, ids, ptr, cos, sin, pos)
    kw.update(q_norm=True, norm_eps=0.125, q_is_rotated=False, attn_sink=sink)
    out = fused_norm_rope_attn_rope_cast_bf16(*args, **kw)
    buffers = dict(zip(("out", "out_scale", "max_logits", "lse"), out))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fused_norm_rope_attn_rope_cast_bf16(*args, **kw, **buffers)
    # Make the norm scale change after capture, including zero-valued heads.
    q.mul_(0.25)
    q[:, ::11] = 0
    graph.replay()
    normalized = (
        q.float()
        * torch.rsqrt(q.float().square().mean(-1, keepdim=True) + kw["norm_eps"])
    ).bfloat16()
    _, mx, lse = dense_bf16_reference(
        rotate(normalized, cos, sin, pos).bfloat16(), kv, rows, cos, sin, pos, sink
    )
    torch.testing.assert_close(out[2], mx, rtol=1e-4, atol=3e-5)
    torch.testing.assert_close(out[3], lse, rtol=1e-4, atol=3e-5)


# Two-source FP8 views and independent CSR ranges.


def two_source_inputs(
    heads=64,
    layout="interleaved",
    mode="raw",
    wide=False,
    with_sink=True,
    valid_indices=False,
):
    torch.manual_seed(9821 + heads)
    tokens = 8 if valid_indices and wide else 6
    decoded = []
    views = []
    for source, count in enumerate((37, 79)):
        original = torch.randn(count, 512, device="cuda", dtype=torch.bfloat16) * 0.25
        values, scales = quantize_fp8(original)
        if layout == "interleaved":
            cache = pack_rows(values, scales)
            data, sf = (cache[:, :512].view(torch.float8_e4m3fn), cache[:, 512:])
        elif layout == "separate":
            data, sf = (values, scales)
        else:
            data_storage = torch.full(
                (count, 548 + source * 16), 255, device="cuda", dtype=torch.uint8
            )
            scale_storage = torch.full(
                (count, 36 + source * 8), 255, device="cuda", dtype=torch.uint8
            )
            data = data_storage[:, 4:516].view(torch.float8_e4m3fn)
            sf = scale_storage[:, 4:20]
            data.copy_(values)
            sf.copy_(scales)
        decoded.append(
            (
                values.float()
                * torch.exp2(scales.float() - 127).repeat_interleave(32, -1)
            ).bfloat16()
        )
        views.append((data, sf.view(torch.float8_e8m0fnu)))
    counts = (
        ([0, 1, 31, 33, 65, 513], [0, 2, 33, 65, 97, 640])
        if wide
        else ([0, 1, 7, 31, 32, 65], [0, 0, 3, 9, 33, 47])
    )
    if valid_indices:
        counts = (
            ([0, 1, 0, 31, 64, 65, 513, 128], [0, 2, 2, 33, 64, 97, 640, 0])
            if wide
            else ([0, 1, 31, 64, 128, 129], [1, 0, 33, 64, 128, 65])
        )
    source_rows, indices, pointers = ([], [], [])
    for source, sizes in enumerate(counts):
        rows = []
        for n in sizes:
            ids = torch.randint(
                len(decoded[source]), (n,), device="cuda", dtype=torch.int32
            )
            if not valid_indices:
                ids[::11] = -1
                ids[1::17] = len(decoded[source]) + 101
            rows.append(ids)
        ids, ptr = csr(rows, torch.int32, 2**31 - 1)
        if wide and source == 0:
            padded = torch.full(
                (tokens * 1200,), 2**31 - 1, device="cuda", dtype=torch.int32
            )
            padded[: ids.numel()] = ids
            ids = padded
        source_rows.append(rows)
        indices.append(ids)
        pointers.append(ptr)
    q = torch.randn(tokens, heads, 512, device="cuda", dtype=torch.bfloat16) * 0.125
    angles = torch.randn(tokens, 32, device="cuda")
    cos, sin = (angles.cos().bfloat16(), angles.sin().bfloat16())
    pos = torch.arange(tokens, device="cuda", dtype=torch.int64)
    sink = torch.linspace(-3, 3, heads, device="cuda")
    sink[::11] = -torch.inf
    if not with_sink:
        sink.fill_(-torch.inf)
    reference_q = q
    if mode == "norm":
        reference_q = (
            q.float() * torch.rsqrt(q.float().square().mean(-1, keepdim=True) + 0.125)
        ).bfloat16()
    if mode == "rotated":
        q = rotate(q, cos, sin, pos).bfloat16()
        reference_q = q
    rows = []
    for t in range(tokens):
        prefix = source_rows[0][t]
        extend = source_rows[1][t]
        rows.append(
            torch.cat(
                (
                    prefix[(prefix >= 0) & (prefix < 37)],
                    extend[(extend >= 0) & (extend < 79)] + 37,
                )
            )
        )
    kwargs = {
        "q": q,
        "unified_kv": views[0][0],
        "unified_kv_scale": views[0][1],
        "kv_indices_prefix": indices[0],
        "kv_indptr_prefix": pointers[0],
        "kv": views[1][0],
        "kv_scale": views[1][1],
        "kv_indices_extend": indices[1],
        "kv_indptr_extend": pointers[1],
        "cos": cos,
        "sin": sin,
        "positions": pos,
        "attn_sink": sink if with_sink else None,
        "q_is_rotated": mode in ("rotated",),
        "q_norm": mode == "norm",
        "norm_eps": 0.125,
    }
    expected = dense_fp8_qk_reference(
        reference_q, torch.cat(decoded), rows, cos, sin, pos, sink, mode != "rotated"
    )
    return (kwargs, expected)


def check_two_source_dense(heads, layout, mode, wide, with_sink, valid_indices):
    kwargs, (expected, mx, lse) = two_source_inputs(
        heads, layout, mode, wide, with_sink, valid_indices
    )
    out = fused_v41(
        **kwargs, max_logits=torch.empty_like(mx), lse=torch.empty_like(lse)
    )
    torch.testing.assert_close(out[2], mx, rtol=0.0001, atol=3e-05)
    torch.testing.assert_close(out[3], lse, rtol=0.0001, atol=3e-05)
    _check_output(dequantize(*out[:2]), expected)
    assert float((dequantize(*out[:2]) - expected).norm() / expected.norm()) < 0.035
    if not valid_indices or wide:
        assert torch.count_nonzero(dequantize(*out[:2])[0]) == 0


def check_two_source_empty_and_bounds(heads, empty, large_grid):
    tokens = 0 if empty == "tokens" else 512 if large_grid else 3
    q = torch.zeros(tokens, heads, 512, device="cuda", dtype=torch.bfloat16)
    counts = (
        0 if empty in ("prefix", "both") else 2,
        0 if empty in ("extend", "both") else 7,
    )
    sources = []
    for rows, value in zip(counts, (2.0, 1.0)):
        sources.append(
            quantize_fp8(
                torch.full((rows, 512), value, device="cuda", dtype=torch.bfloat16)
            )
        )
    prefix = torch.tensor([1, -1, 100] * tokens, device="cuda", dtype=torch.int32)
    extend = torch.tensor([6, -1, 100] * tokens, device="cuda", dtype=torch.int32)
    ptr = torch.arange(tokens + 1, device="cuda", dtype=torch.int32) * 3
    if heads == 128:
        prefix = torch.cat(
            (
                prefix,
                torch.full(
                    (max(tokens, 1) * 1200,),
                    2**31 - 1,
                    device="cuda",
                    dtype=torch.int32,
                ),
            )
        )
    kwargs = {
        "q": q,
        "unified_kv": sources[0][0],
        "unified_kv_scale": sources[0][1],
        "kv_indices_prefix": prefix,
        "kv_indptr_prefix": ptr,
        "cos": torch.ones(1, 32, device="cuda", dtype=torch.bfloat16),
        "sin": torch.zeros(1, 32, device="cuda", dtype=torch.bfloat16),
        "positions": torch.zeros(tokens, device="cuda", dtype=torch.int32),
    }
    if empty != "omitted":
        kwargs.update(
            kv=sources[1][0],
            kv_scale=sources[1][1],
            kv_indices_extend=extend,
            kv_indptr_extend=ptr,
        )
    out = fused_v41(**kwargs, lse=torch.empty(tokens, heads, device="cuda"))
    live = int(counts[0] > 0) + int(counts[1] > 0 and empty != "omitted")
    expected = (
        2 * int(counts[0] > 0) + int(counts[1] > 0 and empty != "omitted")
    ) / max(live, 1)
    _check_output(dequantize(*out[:2]), torch.full_like(dequantize(*out[:2]), expected))
    if live:
        torch.testing.assert_close(
            out[3],
            torch.full_like(out[3], float(torch.log(torch.tensor(float(live))))),
            rtol=1e-05,
            atol=1e-06,
        )
    else:
        assert torch.isposinf(out[3]).all()
    assert out[2] is None


def check_two_source_rescale(heads, mixed_scales):
    kwargs, _ = two_source_inputs(heads, "padded", "rotated", wide=True)
    q = kwargs["q"]
    if mixed_scales:
        exponents = torch.randint(-9, 4, (*q.shape[:2], 16), device=q.device)
        q.mul_(torch.exp2(exponents.float()).repeat_interleave(32, -1).bfloat16())
    values, codes = quantize_fp8(q)
    query = (
        values.float() * torch.exp2(codes.float() - 127).repeat_interleave(32, -1)
    ).reshape_as(q)
    stats = torch.empty(query.shape[:2], device="cuda")
    out = fused_v41(**kwargs, max_logits=torch.empty_like(stats), lse=stats)
    for t in range(len(query)):
        selected = []
        for data, scale, ids, ptr in [
            (
                kwargs["unified_kv"],
                kwargs["unified_kv_scale"],
                kwargs["kv_indices_prefix"],
                kwargs["kv_indptr_prefix"],
            ),
            (
                kwargs["kv"],
                kwargs["kv_scale"],
                kwargs["kv_indices_extend"],
                kwargs["kv_indptr_extend"],
            ),
        ]:
            rows = ids[int(ptr[t]) : int(ptr[t + 1])].long()
            rows = rows[(rows >= 0) & (rows < len(data))]
            decoded = data.float() * torch.exp2(
                scale.view(torch.uint8).float() - 127
            ).repeat_interleave(32, -1)
            selected.append(decoded[rows])
        values = torch.cat(selected)
        if not len(values):
            assert torch.count_nonzero(dequantize(*out[:2])[t]) == 0
            continue
        logits = query[t] @ values.T * 512 ** (-0.5)
        probs = torch.cat((logits, kwargs["attn_sink"][:, None]), -1).softmax(-1)[
            :, : len(values)
        ]
        expected = rotate(
            (probs @ values).bfloat16()[None],
            kwargs["cos"],
            kwargs["sin"],
            kwargs["positions"][t : t + 1],
            inverse=True,
        )[0]
        torch.testing.assert_close(
            out[2][t], logits.max(-1).values, rtol=0.0001, atol=3e-05
        )
        torch.testing.assert_close(
            out[3][t], logits.logsumexp(-1), rtol=0.0001, atol=3e-05
        )
        _check_output(dequantize(*out[:2])[t], expected)


def check_two_source_graph_replay(heads, mode, valid_indices):
    input_mode = mode
    kwargs, _ = two_source_inputs(
        heads, "padded", input_mode, wide=True, valid_indices=valid_indices
    )
    out = fused_v41(**kwargs)
    assert out[2:] == (None, None)
    buffers = {"out": out[0], "out_scale": out[1]}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            fused_v41(**kwargs, **buffers)
        kwargs["kv"].view(torch.uint8).zero_()
        kwargs["kv_scale"].view(torch.uint8).fill_(127)
        kwargs["kv_indices_extend"].fill_(-1)
        kwargs["q"].mul_(0.5)
        expected = fused_v41(**kwargs)
        for _ in range(3):
            out[0].view(torch.uint8).fill_(255)
            out[1].view(torch.uint8).fill_(255)
            graph.replay()
            for actual, reference in zip(out[:2], expected[:2]):
                torch.testing.assert_close(
                    actual.view(torch.uint8),
                    reference.view(torch.uint8),
                    rtol=0,
                    atol=0,
                )
    torch.cuda.current_stream().wait_stream(stream)


def check_two_source_contract(bad):
    kwargs, _ = two_source_inputs(mode="raw")
    if bad == "prefix_dtype":
        kwargs["unified_kv"] = kwargs["unified_kv"].bfloat16()
    elif bad == "scale_dtype":
        kwargs["kv_scale"] = kwargs["kv_scale"].float()
    elif bad == "prefix_rows":
        kwargs["unified_kv_scale"] = kwargs["unified_kv_scale"][:-1]
    elif bad == "extend_rows":
        kwargs["kv_scale"] = kwargs["kv_scale"][:-1]
    elif bad == "prefix_indices":
        kwargs["kv_indices_prefix"] = kwargs["kv_indices_prefix"].long()
    elif bad == "extend_indices":
        kwargs["kv_indices_extend"] = kwargs["kv_indices_extend"].long()
    elif bad == "prefix_ptr":
        kwargs["kv_indptr_prefix"] = kwargs["kv_indptr_prefix"].long()
    elif bad == "missing_scale":
        kwargs["kv_scale"] = None
    elif bad == "missing_ptr":
        kwargs["kv_indptr_extend"] = None
    elif bad == "channel_stride":
        kwargs["unified_kv"] = torch.empty(
            37, 1024, device="cuda", dtype=torch.float8_e4m3fn
        )[:, ::2]
    elif bad == "row_stride":
        kwargs["unified_kv"] = torch.empty(
            37, 529, device="cuda", dtype=torch.float8_e4m3fn
        )[:, :512]
    elif bad == "unaligned":
        kwargs["unified_kv"] = torch.empty(
            37, 516, device="cuda", dtype=torch.float8_e4m3fn
        )[:, 1:513]
    elif bad == "out_alias":
        kwargs["out"] = kwargs["q"].view(6, 8, 4096)
    elif bad == "stat_alias":
        stats = torch.empty(6, 64, device="cuda")
        kwargs.update(lse=stats, max_logits=stats)
    elif bad == "norm_eps":
        kwargs["norm_eps"] = 0
    elif bad == "backend":
        kwargs["backend"] = "invalid"
    with _raises((ValueError, RuntimeError)):
        fused_v41(**kwargs)


def check_two_source_h64_causal_prefill(
    tokens, topk, mode, heads=64, splits=1, sliding_window=False
):
    torch.manual_seed(23917 + topk)
    prefix_rows = 65536
    values, scales = quantize_fp8(
        torch.randn(prefix_rows + tokens, 512, device="cuda", dtype=torch.bfloat16)
        * 0.25
    )
    packed = pack_rows(values, scales)
    prefix, extend = (packed[:prefix_rows], packed[prefix_rows:])
    pids = torch.randint(prefix_rows, (tokens, topk), device="cuda", dtype=torch.int32)
    pp = torch.arange(tokens + 1, device="cuda", dtype=torch.int32) * topk
    lengths = torch.arange(1, tokens + 1, device="cuda", dtype=torch.int32).clamp_max(
        topk
    )
    ep = torch.cat(
        (torch.zeros(1, device="cuda", dtype=torch.int32), lengths.cumsum(0).int())
    )
    columns = torch.arange(topk, device="cuda", dtype=torch.int32).expand(tokens, -1)
    eids = columns[columns < lengths[:, None]]
    if sliding_window:
        prefix_ids, extend_ids = ([], [])
        for j in range(tokens):
            old_swa = max(127 - j, 0)
            prefix_ids.append(
                torch.cat(
                    (
                        pids[j],
                        torch.arange(
                            prefix_rows - old_swa,
                            prefix_rows,
                            device="cuda",
                            dtype=torch.int32,
                        ),
                    )
                )
            )
            extend_ids.append(
                torch.arange(max(0, j - 127), j + 1, device="cuda", dtype=torch.int32)
            )
        pids, pp = csr(prefix_ids, torch.int32, 2**31 - 1)
        eids, ep = csr(extend_ids, torch.int32, 2**31 - 1)
    q = torch.randn(tokens, heads, 512, device="cuda", dtype=torch.bfloat16) * 0.125
    angles = torch.randn(tokens, 32, device="cuda")
    cos, sin = (angles.cos().bfloat16(), angles.sin().bfloat16())
    pos = torch.arange(tokens, device="cuda", dtype=torch.int32)
    sink = torch.linspace(-3, 3, heads, device="cuda")
    sink[::11] = -torch.inf
    reference_q = q
    if mode == "norm":
        reference_q = (
            q.float() * torch.rsqrt(q.float().square().mean(-1, keepdim=True) + 0.125)
        ).bfloat16()
    query = q
    workspace = None
    if splits > 1:
        count = tokens * splits * heads * 516
        storage = torch.full((count + 8,), 1515870810, device="cuda", dtype=torch.int32)
        workspace = (
            storage[4:-4].view(torch.float32).reshape(tokens, splits, heads, 516)
        )
        workspace.fill_(torch.nan)
    out = fused_v41(
        q=query,
        unified_kv=prefix[:, :512].view(torch.float8_e4m3fn),
        unified_kv_scale=prefix[:, 512:].view(torch.float8_e8m0fnu),
        kv_indices_prefix=pids.flatten(),
        kv_indptr_prefix=pp,
        kv=extend[:, :512].view(torch.float8_e4m3fn),
        kv_scale=extend[:, 512:].view(torch.float8_e8m0fnu),
        kv_indices_extend=eids,
        kv_indptr_extend=ep,
        cos=cos,
        sin=sin,
        positions=pos,
        attn_sink=sink,
        q_is_rotated=False,
        q_norm=mode == "norm",
        norm_eps=0.125,
        num_splits=splits,
        workspace=workspace,
        max_logits=torch.empty(tokens, heads, device="cuda"),
        lse=torch.empty(tokens, heads, device="cuda"),
    )
    probes = sorted({0, tokens // 2 - 1, tokens // 2, tokens - 1})
    if sliding_window:
        probes = sorted(set(probes) | {126, 127, 128})
    pids = pids.flatten()
    rows = [
        torch.cat(
            (
                pids[int(pp[t]) : int(pp[t + 1])],
                eids[int(ep[t]) : int(ep[t + 1])] + prefix_rows,
            )
        )
        for t in probes
    ]
    decoded = (
        values.float() * torch.exp2(scales.float() - 127).repeat_interleave(32, -1)
    ).bfloat16()
    expected, mx, lse = dense_fp8_qk_reference(
        reference_q[probes], decoded, rows, cos, sin, pos[probes], sink, True
    )
    torch.testing.assert_close(out[2][probes], mx, rtol=0.0001, atol=3e-05)
    torch.testing.assert_close(out[3][probes], lse, rtol=0.0001, atol=3e-05)
    _check_output(dequantize(*out[:2])[probes], expected)
    assert (
        float((dequantize(*out[:2])[probes] - expected).norm() / expected.norm())
        < 0.035
    )
    if workspace is not None:
        assert bool((storage[:4] == 1515870810).all())
        assert bool((storage[-4:] == 1515870810).all())


def check_two_source_h64_q_scale_groups(rotated, valid_indices, extend):
    kwargs, _ = two_source_inputs(wide=True, valid_indices=valid_indices)
    q = kwargs["q"]
    groups = torch.arange(16, device=q.device)
    heads = torch.arange(64, device=q.device)
    factors = torch.exp2(((groups[None, :] * 3 + heads[:, None]) % 13 - 6).float())
    q.mul_(factors.repeat_interleave(32, -1).bfloat16())
    rotated_q = rotate(q, kwargs["cos"], kwargs["sin"], kwargs["positions"]).bfloat16()
    if rotated:
        kwargs.update(q=rotated_q, q_is_rotated=True)
    if not extend:
        kwargs.update(
            kv=None, kv_scale=None, kv_indices_extend=None, kv_indptr_extend=None
        )
    kwargs.update(
        max_logits=torch.empty(q.shape[:2], device=q.device),
        lse=torch.empty(q.shape[:2], device=q.device),
    )
    actual = fused_v41(**kwargs)
    kwargs.update(
        q=rotated_q,
        q_is_rotated=True,
        max_logits=torch.empty_like(actual[2]),
        lse=torch.empty_like(actual[3]),
    )
    expected = fused_v41(**kwargs)
    for x, y in zip(actual, expected):
        torch.testing.assert_close(
            x.view(torch.uint8), y.view(torch.uint8), rtol=0, atol=0
        )


def check_two_source_rope_storage_offset(heads, mode):
    kwargs, (_, mx, lse) = two_source_inputs(heads, "padded", mode, True, True, True)
    reference = fused_v41(
        **kwargs, max_logits=torch.empty_like(mx), lse=torch.empty_like(lse)
    )
    # Contiguous BF16 views can start two or six bytes past an aligned allocation.
    for name, offset in (("cos", 1), ("sin", 3)):
        original = kwargs[name]
        storage = torch.empty(
            original.numel() + offset, device=original.device, dtype=original.dtype
        )
        view = storage[offset:].view_as(original)
        view.copy_(original)
        assert view.is_contiguous() and view.data_ptr() % 8 != 0
        kwargs[name] = view
    actual = fused_v41(
        **kwargs, max_logits=torch.empty_like(mx), lse=torch.empty_like(lse)
    )
    for out, expected in zip(actual, reference):
        torch.testing.assert_close(
            out.view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0
        )


def check_two_source_scale_output_storage_offset(heads, mode, offset):
    kwargs, (_, mx, lse) = two_source_inputs(heads, "padded", mode, True, True, True)
    reference = fused_v41(
        **kwargs, max_logits=torch.empty_like(mx), lse=torch.empty_like(lse)
    )
    storage = torch.empty(
        reference[1].numel() + offset, device="cuda", dtype=torch.uint8
    )
    scales = storage[offset:].view(reference[1].dtype).view_as(reference[1])
    assert scales.is_contiguous() and scales.data_ptr() % 4 != 0
    actual = fused_v41(
        **kwargs,
        out_scale=scales,
        max_logits=torch.empty_like(mx),
        lse=torch.empty_like(lse),
    )
    assert actual[1].data_ptr() == scales.data_ptr()
    for out, expected in zip(actual, reference):
        torch.testing.assert_close(
            out.view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0
        )


def check_two_source_index_storage_offset(heads, mode, offset, valid_indices):
    kwargs, (_, mx, lse) = two_source_inputs(
        heads, "padded", mode, True, True, valid_indices
    )
    reference = fused_v41(
        **kwargs, max_logits=torch.empty_like(mx), lse=torch.empty_like(lse)
    )
    for name in ("kv_indices_prefix", "kv_indices_extend"):
        original = kwargs[name]
        storage = torch.empty(
            original.numel() + offset, device=original.device, dtype=original.dtype
        )
        view = storage[offset:].view_as(original)
        view.copy_(original)
        assert view.is_contiguous() and view.data_ptr() % 16 != 0
        kwargs[name] = view
    actual = fused_v41(
        **kwargs, max_logits=torch.empty_like(mx), lse=torch.empty_like(lse)
    )
    for out, expected in zip(actual, reference):
        torch.testing.assert_close(
            out.view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0
        )


def check_fp8_split_dense(heads, layout, mode, splits, valid_indices, with_sink):
    kwargs, (expected, mx, lse) = two_source_inputs(
        heads, layout, mode, True, with_sink, valid_indices
    )
    out = fused_v41(
        **kwargs,
        num_splits=splits,
        max_logits=torch.empty_like(mx),
        lse=torch.empty_like(lse),
    )
    torch.testing.assert_close(out[2], mx, rtol=0.0001, atol=3e-05)
    torch.testing.assert_close(out[3], lse, rtol=0.0001, atol=3e-05)
    _check_output(dequantize(*out[:2]), expected)
    assert float((dequantize(*out[:2]) - expected).norm() / expected.norm()) < 0.035


def check_fp8_decode_ring_view(heads, splits, sources):
    q = torch.zeros(1, heads, 512, device="cuda", dtype=torch.bfloat16)
    pv, ps = quantize_fp8(torch.full((97, 512), 2.0, device="cuda"))
    pool = pack_rows(pv, ps)
    ring_values = (1 + torch.arange(71, device="cuda") % 8).float()
    ev, es = quantize_fp8(ring_values[:, None].expand(71, 512))
    ring = pack_rows(ev, es)[7:]
    pi = torch.tensor([2, 90], device="cuda", dtype=torch.int32)
    ei = torch.arange(59, 99, device="cuda", dtype=torch.int32) % 64
    pn = pi.numel() if sources in ("both", "prefix") else 0
    en = ei.numel() if sources in ("both", "extend") else 0
    pp = torch.tensor([0, pn], device="cuda", dtype=torch.int32)
    ep = torch.tensor([0, en], device="cuda", dtype=torch.int32)
    mx, lse = (
        torch.empty(1, heads, device="cuda"),
        torch.empty(1, heads, device="cuda"),
    )
    kwargs = {
        "q": q,
        "unified_kv": pool[:, :512].view(torch.float8_e4m3fn),
        "unified_kv_scale": pool[:, 512:],
        "kv_indices_prefix": pi,
        "kv_indptr_prefix": pp,
        "kv": ring[:, :512].view(torch.float8_e4m3fn),
        "kv_scale": ring[:, 512:],
        "kv_indices_extend": ei,
        "kv_indptr_extend": ep,
        "cos": torch.ones(1, 32, device="cuda", dtype=torch.bfloat16),
        "sin": torch.zeros(1, 32, device="cuda", dtype=torch.bfloat16),
        "positions": torch.zeros(1, device="cuda", dtype=torch.int32),
        "num_splits": splits,
        "max_logits": mx,
        "lse": lse,
    }
    out = fused_v41(**kwargs)
    expected = (2 * pn + ring_values[7:][ei[:en].long()].sum()) / max(1, pn + en)
    _check_output(
        dequantize(*out[:2]),
        torch.full_like(dequantize(*out[:2]), expected.bfloat16().float()),
    )
    torch.testing.assert_close(
        mx, torch.full_like(mx, 0 if pn + en else -torch.inf), rtol=0, atol=0
    )
    expected_lse = (
        torch.log(torch.tensor(float(pn + en), device="cuda")) if pn + en else torch.inf
    )
    torch.testing.assert_close(
        lse, torch.full_like(lse, expected_lse), rtol=0.0001, atol=3e-05
    )


def check_fp8_split_graph_replay(heads, mode):
    kwargs, (_, mx, lse) = two_source_inputs(heads, "padded", mode, True, True, True)
    t = kwargs["q"].shape[0]
    kwargs.update(
        num_splits=4,
        workspace=torch.empty(t, 4, heads, 516, device="cuda"),
        out=torch.empty(t, heads // 8, 4096, device="cuda", dtype=torch.float8_e4m3fn),
        out_scale=torch.empty(
            t, heads // 8, 128, device="cuda", dtype=torch.float8_e8m0fnu
        ),
        max_logits=torch.empty_like(mx),
        lse=torch.empty_like(lse),
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fused_v41(**kwargs)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            fused_v41(**kwargs)
        for empty in [False, True, False]:
            kwargs["kv_indices_prefix"].fill_(-1 if empty else 4)
            kwargs["kv_indices_extend"].fill_(-1 if empty else 8)
            kwargs["kv_indptr_prefix"][1:-1].zero_()
            kwargs["kv_indptr_extend"][1:-1].zero_()
            expected = tuple(x.clone() for x in fused_v41(**kwargs))
            kwargs["workspace"].fill_(torch.nan)
            graph.replay()
            for actual, ref in zip(
                (
                    kwargs["out"],
                    kwargs["out_scale"],
                    kwargs["max_logits"],
                    kwargs["lse"],
                ),
                expected,
            ):
                torch.testing.assert_close(
                    actual.view(torch.uint8), ref.view(torch.uint8), rtol=0, atol=0
                )
    torch.cuda.current_stream().wait_stream(stream)


def check_fp8_split_contract(bad):
    kwargs, _ = two_source_inputs(mode="raw")
    t, h, _ = kwargs["q"].shape
    kwargs.update(num_splits=2)
    if bad == "count":
        kwargs["num_splits"] = 33
    elif bad == "fraction":
        kwargs["num_splits"] = 1.5
    elif bad == "workspace_shape":
        kwargs["workspace"] = torch.empty(t, 2, h, 512, device="cuda")
    elif bad == "workspace_dtype":
        kwargs["workspace"] = torch.empty(
            t, 2, h, 516, device="cuda", dtype=torch.bfloat16
        )
    elif bad == "workspace_overlap":
        kwargs["workspace"] = torch.empty(t, 2, h, 516, device="cuda")
        kwargs["lse"] = kwargs["workspace"].flatten()[: t * h].view(t, h)
    else:
        kwargs["num_splits"] = 1
        kwargs["workspace"] = torch.empty(t, 1, h, 516, device="cuda")
    with _raises((ValueError, RuntimeError)):
        fused_v41(**kwargs)


def check_fp8_explicit_workspace(heads, mode, splits):
    kwargs, (expected, mx, lse) = two_source_inputs(heads, "padded", mode, True)
    tokens = kwargs["q"].shape[0]
    workspace = torch.full((tokens, splits, heads, 516), torch.nan, device="cuda")
    kwargs.update(
        num_splits=splits,
        workspace=workspace,
        max_logits=torch.empty_like(mx),
        lse=torch.empty_like(lse),
    )
    with patch(
        "aiter.ops.fused_norm_rope_attn_rope_cast._fused_norm_rope_attn_rope_cast_fwd",
        wraps=fused_v41_fwd,
    ) as native:
        out = fused_v41(**kwargs)
        assert native.call_args.args[21] == splits
        assert native.call_args.args[22] is workspace
    _check_output(dequantize(*out[:2]), expected)
    torch.testing.assert_close(out[2], mx, rtol=0.0001, atol=3e-05)
    torch.testing.assert_close(out[3], lse, rtol=0.0001, atol=3e-05)


def check_fp8_auto_split(heads, mode):
    kwargs, (expected, mx, lse) = two_source_inputs(heads, "padded", mode, True)
    kwargs.update(max_logits=torch.empty_like(mx), lse=torch.empty_like(lse))
    with patch(
        "aiter.ops.fused_norm_rope_attn_rope_cast._fused_norm_rope_attn_rope_cast_fwd",
        wraps=fused_v41_fwd,
    ) as native:
        out = fused_v41(**kwargs)
        splits, workspace = native.call_args.args[21:23]
        assert 1 < splits <= 32
        assert workspace.shape == (expected.shape[0], splits, heads, 516)
        _check_output(dequantize(*out[:2]), expected)
        torch.testing.assert_close(out[2], mx, rtol=0.0001, atol=3e-05)
        torch.testing.assert_close(out[3], lse, rtol=0.0001, atol=3e-05)
        out = fused_v41(**kwargs, num_splits=1)
        assert native.call_args.args[21] == 1
        assert native.call_args.args[22] is None
        _check_output(dequantize(*out[:2]), expected)
        torch.testing.assert_close(out[2], mx, rtol=0.0001, atol=3e-05)
        torch.testing.assert_close(out[3], lse, rtol=0.0001, atol=3e-05)


def check_fp8_split_auto_and_poisoned_workspace(heads, mode, valid_indices, splits):
    kwargs, (expected, mx, lse) = two_source_inputs(
        heads, "padded", mode, True, False, valid_indices
    )
    out = fused_v41(
        **kwargs, max_logits=torch.empty_like(mx), lse=torch.empty_like(lse)
    )
    _check_output(dequantize(*out[:2]), expected)
    torch.testing.assert_close(out[2], mx, rtol=0.0001, atol=3e-05)
    torch.testing.assert_close(out[3], lse, rtol=0.0001, atol=3e-05)
    t = kwargs["q"].shape[0]
    workspace = torch.full((t, splits, heads, 516), torch.nan, device="cuda")
    for ids in (kwargs["kv_indices_prefix"], kwargs["kv_indices_extend"]):
        ids.fill_(-1)
    for sink in (
        None,
        torch.full((heads,), -torch.inf, device="cuda"),
        torch.full((heads,), 100.0, device="cuda"),
    ):
        kwargs["attn_sink"] = sink
        workspace.fill_(torch.nan)
        out = fused_v41(
            **kwargs,
            num_splits=splits,
            workspace=workspace,
            max_logits=torch.empty_like(mx),
            lse=torch.empty_like(lse),
        )
        assert torch.count_nonzero(dequantize(*out[:2])) == 0
        assert torch.count_nonzero(dequantize(*out[:2])) == 0
        assert torch.isneginf(out[2]).all()
        assert torch.isposinf(out[3]).all()


def check_fp8_split_large_grid_replay(heads, mode, valid_indices, layout, splits):
    kwargs, (expected, mx, lse) = two_source_inputs(
        heads, layout, mode, True, True, valid_indices
    )
    original_tokens = kwargs["q"].shape[0]
    target_tokens = 128 // (heads // 64) if splits == 1 else original_tokens * 22
    repeats = (target_tokens + original_tokens - 1) // original_tokens
    for key in ("q",):
        if kwargs[key] is not None:
            x = kwargs[key]
            kwargs[key] = (
                x.view(torch.uint8).repeat(repeats, 1, 1)[:target_tokens].view(x.dtype)
            )
    kwargs["positions"] = kwargs["positions"].repeat(repeats)[:target_tokens]
    for source in ("prefix", "extend"):
        pk, ik = ("kv_indptr_" + source, "kv_indices_" + source)
        ptr, ids = (kwargs[pk], kwargs[ik])
        count = int(ptr[-1])
        kwargs[ik] = ids[:count].repeat(repeats)
        kwargs[pk] = torch.cat(
            [ptr[:-1] + i * count for i in range(repeats)] + [ptr[-1:] * repeats]
        )
        kwargs[pk] = kwargs[pk][: target_tokens + 1].contiguous()
        kwargs[ik] = kwargs[ik][: int(kwargs[pk][-1])].contiguous()
    expected = expected.repeat(repeats, 1, 1)[:target_tokens]
    mx = mx.repeat(repeats, 1)[:target_tokens]
    lse = lse.repeat(repeats, 1)[:target_tokens]
    t = kwargs["q"].shape[0]
    kwargs.update(
        num_splits=splits,
        workspace=(
            torch.full((t, splits, heads, 516), torch.nan, device="cuda")
            if splits > 1
            else None
        ),
        max_logits=torch.empty_like(mx),
        lse=torch.empty_like(lse),
    )
    out = fused_v41(**kwargs)
    kwargs["out"], kwargs["out_scale"] = out[:2]
    _check_output(dequantize(*out[:2]), expected)
    torch.testing.assert_close(out[2], mx, rtol=0.0001, atol=3e-05)
    torch.testing.assert_close(out[3], lse, rtol=0.0001, atol=3e-05)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fused_v41(**kwargs)
    for empty in [False, True, False]:
        if empty:
            kwargs["kv_indices_prefix"].fill_(-1)
            kwargs["kv_indices_extend"].fill_(-1)
        elif torch.all(kwargs["kv_indices_prefix"] == -1):
            kwargs["kv_indices_prefix"].fill_(4)
            kwargs["kv_indices_extend"].fill_(8)
        if empty:
            kwargs["kv_indptr_prefix"][1:-1].zero_()
            kwargs["kv_indptr_extend"][1:-1].zero_()
        refs = tuple(x.clone() for x in fused_v41(**kwargs))
        for _ in range(4):
            if kwargs["workspace"] is not None:
                kwargs["workspace"].fill_(torch.nan)
            graph.replay()
            for actual, ref in zip(out, refs):
                torch.testing.assert_close(
                    actual.view(torch.uint8), ref.view(torch.uint8), rtol=0, atol=0
                )


def check_shared_kv_wave_boundaries(tokens, mode, valid_indices, heads):
    _check_shared_kv_wave_boundary(tokens, mode, valid_indices, heads)


def _check_shared_kv_wave_boundary(
    tokens,
    mode,
    valid_indices,
    heads,
    capacity=1200,
    layout="padded",
    exercise_common=False,
    splits=0,
    output_only=False,
    with_sink=True,
    extend_capacity=None,
):
    kwargs, (expected, mx, lse) = two_source_inputs(
        heads, layout, mode, wide=True, valid_indices=valid_indices, with_sink=with_sink
    )
    selected = (torch.arange(tokens, device="cuda") + 5) % kwargs["q"].shape[0]
    for key in ("q",):
        if kwargs[key] is not None:
            value = kwargs[key]
            kwargs[key] = (
                value.view(torch.uint8).index_select(0, selected).view(value.dtype)
            )
    kwargs["positions"] = kwargs["positions"].index_select(0, selected)
    if exercise_common:
        kwargs["positions"] = kwargs["positions"].int()
    for source in ("prefix", "extend"):
        ptr = kwargs[f"kv_indptr_{source}"].tolist()
        ids = kwargs[f"kv_indices_{source}"]
        rows = [ids[ptr[i] : ptr[i + 1]] for i in selected.tolist()]
        new_ids, new_ptr = csr(rows, torch.int32, 2**31 - 1)
        kwargs[f"kv_indices_{source}"] = new_ids
        kwargs[f"kv_indptr_{source}"] = new_ptr

    def pad_indices(source, total):
        key = f"kv_indices_{source}"
        ids = kwargs[key]
        assert total >= ids.numel()
        kwargs[key] = torch.nn.functional.pad(
            ids, (0, total - ids.numel()), value=2**31 - 1
        )

    if extend_capacity is not None:
        pad_indices("extend", tokens * extend_capacity)
    pad_indices("prefix", tokens * capacity - kwargs["kv_indices_extend"].numel())
    expected, mx, lse = [x.index_select(0, selected) for x in (expected, mx, lse)]
    kwargs.update(max_logits=torch.empty_like(mx), lse=torch.empty_like(lse))
    kwargs["num_splits"] = splits
    if splits > 1:
        count = tokens * splits * heads * 516
        storage = torch.full((count + 8,), 1515870810, device="cuda", dtype=torch.int32)
        kwargs["workspace"] = (
            storage[4:-4].view(torch.float32).reshape(tokens, splits, heads, 516)
        )
        kwargs["workspace"].fill_(torch.nan)
    out = fused_v41(**kwargs)
    torch.testing.assert_close(out[2], mx, rtol=0.0001, atol=3e-05)
    torch.testing.assert_close(out[3], lse, rtol=0.0001, atol=3e-05)
    _check_output(dequantize(*out[:2]), expected)
    assert float((dequantize(*out[:2]) - expected).norm() / expected.norm()) < 0.035
    kwargs["out"], kwargs["out_scale"] = out[:2]
    outputs = (*out,)
    refs = tuple(x.clone() for x in outputs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fused_v41(**kwargs)
    for _ in range(2):
        for x in outputs:
            x.view(torch.uint8).fill_(255)
        graph.replay()
        for x, ref in zip(outputs, refs):
            torch.testing.assert_close(
                x.view(torch.uint8), ref.view(torch.uint8), rtol=0, atol=0
            )
    if output_only:
        call = dict(kwargs)
        for key in ("max_logits", "lse"):
            call.pop(key)
        actual = fused_v41(**call)
        assert actual[2:] == (None, None)
        assert (
            float((dequantize(*actual[:2]) - expected).norm() / expected.norm()) < 0.035
        )
        refs = tuple(x.clone() for x in actual[:2])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fused_v41(**call)
        for _ in range(2):
            for x in actual[:2]:
                x.view(torch.uint8).fill_(255)
            call["workspace"].fill_(torch.nan)
            graph.replay()
            for x, ref in zip(actual[:2], refs):
                torch.testing.assert_close(
                    x.view(torch.uint8), ref.view(torch.uint8), rtol=0, atol=0
                )
            assert bool((storage[:4] == 1515870810).all())
            assert bool((storage[-4:] == 1515870810).all())
    if exercise_common:
        _, (sinkless_expected, _, _) = two_source_inputs(
            heads, layout, mode, wide=True, valid_indices=valid_indices, with_sink=False
        )
        sinkless_expected = sinkless_expected.index_select(0, selected)
        for variant in ("common", "positions64", "sinkless", "max", "no_lse"):
            call = dict(kwargs)
            call["max_logits"] = None
            if variant == "positions64":
                call["positions"] = call["positions"].long()
            elif variant == "sinkless":
                call["attn_sink"] = None
            elif variant == "max":
                call["max_logits"] = torch.empty_like(mx)
            elif variant == "no_lse":
                call["lse"] = None
            general = dict(
                call, max_logits=torch.empty_like(mx), lse=torch.empty_like(lse)
            )
            reference = [x.clone() for x in fused_v41(**general)]
            actual = fused_v41(**call)
            actual_output = dequantize(*actual[:2])
            expected_output = sinkless_expected if variant == "sinkless" else expected
            _check_output(dequantize(*reference[:2]), expected_output)
            _check_output(actual_output, expected_output)
            for value, ref in zip(actual[2:], reference[2:]):
                if value is not None:
                    torch.testing.assert_close(value, ref, rtol=0.0001, atol=3e-05)
            reference = [x.clone() if x is not None else None for x in actual]
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                fused_v41(**call)
            for value in actual:
                if value is not None:
                    value.view(torch.uint8).fill_(255)
            graph.replay()
            for value, ref in zip(actual, reference):
                if value is not None:
                    torch.testing.assert_close(
                        value.view(torch.uint8), ref.view(torch.uint8), rtol=0, atol=0
                    )
    return out[:2], expected, lse


def check_h64_common_prefill_contract(tokens, mode, layout, valid_indices):
    _check_shared_kv_wave_boundary(
        tokens, mode, valid_indices, 64, layout=layout, exercise_common=True
    )


def check_mid_batch_attention_routes(tokens, heads, mode, layout):
    # Include empty/invalid rows and spare CSR capacity in both Q/output paths.
    _check_shared_kv_wave_boundary(
        tokens, mode, False, heads, 640, layout, exercise_common=True
    )


def check_mid_batch_attention_capacity(tokens, heads, capacity, mode):
    _check_shared_kv_wave_boundary(
        tokens, mode, True, heads, capacity, "interleaved", exercise_common=True
    )


def check_h64_unused_split_flags():
    # Exercise wrapper dispatch without requiring the wide KV pool for a compact tail.
    kwargs, _ = two_source_inputs(64, "separate", "raw")
    tokens = 582
    kwargs["q"] = kwargs["q"][:1].expand(tokens, -1, -1)
    compact = torch.empty(tokens - 512, 2, 64, 516, device="cuda")
    module = "aiter.ops.fused_norm_rope_attn_rope_cast"
    with (
        patch(f"{module}._stream_split_flags") as lookup,
        patch(f"{module}._fused_norm_rope_attn_rope_cast_fwd") as native,
    ):
        public_v41(**kwargs)
        assert native.call_args.args[21] == 1
        public_v41(**kwargs, num_splits=2, workspace=compact)
        assert native.call_args.args[23] is None
        lookup.assert_not_called()


def check_h64_split_pair_reduce(tokens, mode, layout):
    # Two-way H64 decode can reduce each CTA pair inside the attention kernel.
    # It must match the separate reduction bit for bit and leave its flags zero.
    kwargs, _ = two_source_inputs(64, layout, mode, wide=True)
    selected = (torch.arange(tokens, device="cuda") + 5) % kwargs["q"].shape[0]
    q = kwargs["q"]
    kwargs["q"] = q.view(torch.uint8).index_select(0, selected).view(q.dtype)
    kwargs["positions"] = kwargs["positions"].index_select(0, selected)
    for source in ("prefix", "extend"):
        ptr = kwargs[f"kv_indptr_{source}"].tolist()
        ids = kwargs[f"kv_indices_{source}"]
        rows = [ids[ptr[i] : ptr[i + 1]] for i in selected.tolist()]
        ids, ptr = csr(rows, torch.int32, 2**31 - 1)
        kwargs[f"kv_indices_{source}"] = ids
        kwargs[f"kv_indptr_{source}"] = ptr
    stats = torch.empty((tokens, 64), device="cuda")
    kwargs.update(num_splits=2, max_logits=stats, lse=torch.empty_like(stats))
    with patch(
        "aiter.ops.fused_norm_rope_attn_rope_cast._stream_split_flags",
        return_value=None,
    ):
        reference = [x.clone() for x in fused_v41(**kwargs)]
    # 128-byte aligned flags with sentinels on both sides.
    storage = torch.full(
        (tokens * 32 + 64,), 0x5A5A5A5A, device="cuda", dtype=torch.int32
    )
    flags = storage[32:-32]
    flags.zero_()

    def check(outputs):
        for value, ref in zip(outputs, reference):
            torch.testing.assert_close(
                value.view(torch.uint8), ref.view(torch.uint8), rtol=0, atol=0
            )
        assert not bool(flags.any())
        assert bool((storage[:32] == 0x5A5A5A5A).all())
        assert bool((storage[-32:] == 0x5A5A5A5A).all())

    with patch(
        "aiter.ops.fused_norm_rope_attn_rope_cast._fused_norm_rope_attn_rope_cast_fwd",
        wraps=fused_v41_fwd,
    ) as native:
        for _ in range(3):
            check(fused_v41(**kwargs, split_flags=flags))
            assert native.call_args.args[23] is flags
        # Default flags are cached per (device, stream).
        check(fused_v41(**kwargs))
        if tokens > 48:
            assert native.call_args.args[23] is not None
    outputs = fused_v41(**kwargs, split_flags=flags)
    kwargs.update(out=outputs[0], out_scale=outputs[1], split_flags=flags)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fused_v41(**kwargs)
    for _ in range(3):
        for value in outputs:
            value.view(torch.uint8).fill_(255)
        graph.replay()
        torch.cuda.synchronize()
        check(outputs)
    with _raises(RuntimeError, match="split_flags"):
        fused_v41(**dict(kwargs, split_flags=flags[: tokens * 32 - 1]))
    with _raises(RuntimeError, match="split_flags"):
        fused_v41(**dict(kwargs, split_flags=flags.float()))


def check_h64_large_prefill_capacity(tokens, capacity, mode, layout, valid_indices):
    # Spare CSR allocation must not turn padding into attended keys at the route boundary.
    _check_shared_kv_wave_boundary(
        tokens, mode, valid_indices, 64, capacity, layout, exercise_common=True
    )


def check_h128_normalized_decode(tokens, layout):
    # Keep 512+128 slots per query while the actual CSR includes empty and ragged rows.
    packed, expected, lse = _check_shared_kv_wave_boundary(
        tokens, "norm", True, 128, capacity=640, layout=layout, extend_capacity=128
    )
    empty = torch.isposinf(lse).all(dim=-1)
    assert empty.any()
    empty_output = tuple(x.view(torch.uint8)[empty].view(x.dtype) for x in packed)
    _assert_quantized_output(empty_output, expected[empty])


def check_h128_large_shared_kv_capacity(tokens, capacity, mode, layout, valid_indices):
    # Check ragged rows and unused CSR capacity on both sides of the shared-KV threshold.
    _check_shared_kv_wave_boundary(
        tokens, mode, valid_indices, 128, capacity, layout, exercise_common=True
    )


def check_native_split_integer_width_and_error_recovery(bad_splits):
    kwargs, _ = two_source_inputs(128, "padded", "raw")
    tokens, heads, _ = kwargs["q"].shape
    outputs = fused_v41(
        **kwargs,
        max_logits=torch.empty((tokens, heads), device="cuda"),
        lse=torch.empty((tokens, heads), device="cuda"),
    )
    references = [x.clone() for x in outputs]
    native = dict(kwargs)
    native.update(
        out=outputs[0],
        out_scale=outputs[1].view(torch.uint8),
        max_logits=outputs[2],
        lse=outputs[3],
        q_norm=False,
        norm_eps=1e-06,
        softmax_scale=512 ** (-0.5),
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        with _raises(RuntimeError, match="num_splits must be in"):
            fused_v41_fwd(**native, num_splits=bad_splits)
        for output in outputs:
            output.view(torch.uint8).fill_(255)
        fused_v41_fwd(**native)
    torch.cuda.current_stream().wait_stream(stream)
    for output, reference in zip(outputs, references):
        torch.testing.assert_close(
            output.view(torch.uint8), reference.view(torch.uint8), rtol=0, atol=0
        )


def check_wide_decode(heads, tokens, position_dtype):
    args = make_benchmark_inputs(
        tokens,
        heads,
        512,
        128,
        1024,
        torch.bfloat16,
        "unprepared",
        "decode",
        "separate",
    )
    device = args["q"].device
    args["positions"] = args["positions"].flip(0).to(position_dtype)
    # Keep the capture capacities fixed while varying the work per six queries.
    lengths = (torch.arange(tokens, device=device) // 6 * 73) % 513
    lengths[-1].clamp_min_(23)
    indices = args["kv_indices_prefix"]
    live = indices.reshape(tokens, 512)[
        torch.arange(512, device=device) < lengths[:, None]
    ]
    indices[: live.numel()].copy_(live)
    args["kv_indptr_prefix"][1:].copy_(lengths.cumsum(0))
    if (tokens == 528 and heads in (32, 128)) or (tokens == 769 and heads == 64):
        # Capacity per query is an average. Borrow from adjacent rows to
        # exercise both live ranges beyond the 512/128 index cache limits.
        ptr = args["kv_indptr_prefix"]
        ptr[43] = ptr[42] + 513  # Rows 42 and 43 have 511 entries each.
        args["kv_indptr_extend"][1] += 1
    expected = run_torch(args)

    prefix = args["kv_indptr_prefix"]
    extend = args["kv_indptr_extend"]
    ends = prefix[-1:].clone(), extend[-1:].clone()
    # Use compact KV for the independent oracle, before shifting the prefix IDs.
    # At T=144 the 23 + 31 mixed-source row exercises SingleTileH64.
    short_prefix_end = prefix[-2:-1] + 23
    short_extend_end = extend[-2:-1] + 31
    last = dict(
        args,
        q=args["q"][-1:],
        positions=args["positions"][-1:],
        kv_indptr_prefix=torch.cat((prefix[-2:-1], short_prefix_end)),
        kv_indptr_extend=torch.cat((extend[-2:-1], short_extend_end)),
    )
    short_expected = run_torch(last)

    # Above 640, a single length bin selects a different worker count and job mapping.
    if tokens in (641, 768):
        full_prefix = torch.arange(tokens + 1, device=device, dtype=prefix.dtype) * 512
        full_extend = extend.clone()
        full_expected = run_torch(dict(args, kv_indptr_prefix=full_prefix))

    # The same rows start at byte 2**32 in the wide value buffer. Zero-valued
    # low rows make an accidentally truncated byte offset observable.
    first_row = 2**23
    for key in ("unified_kv", "unified_kv_scale"):
        compact = args[key]
        wide = compact.new_empty((first_row + len(compact), compact.size(1)))
        wide[: len(compact)].view(torch.uint8).fill_(
            127 if key.endswith("scale") else 0
        )
        wide[first_row:].copy_(compact)
        args[key] = wide
    indices.add_(first_row)
    out, scales = public_v41(**args)[:2]
    _check_output(dequantize(out, scales), expected)
    if heads == 32 and tokens > 256 and tokens % 256:
        workspace = torch.empty(tokens % 256, 4, heads, 516, device=device).fill_(
            torch.nan
        )
        if tokens == 528:
            for incompatible in (
                {"q_is_rotated": True},
                {
                    "unified_kv": args["unified_kv"][:1024],
                    "unified_kv_scale": args["unified_kv_scale"][:1024],
                },
            ):
                with _raises(RuntimeError, match="compact input layout"):
                    public_v41(
                        **dict(args, **incompatible), num_splits=4, workspace=workspace
                    )
            with _raises(RuntimeError, match="workspace"):
                public_v41(**args, num_splits=4, workspace=workspace[:-1])
            full = torch.empty(tokens, 4, heads, 516, device=device)
            full_out, full_scale = public_v41(**args, num_splits=4, workspace=full)[:2]
            _check_output(dequantize(full_out, full_scale), expected)
        args = dict(args, num_splits=4, workspace=workspace)
    elif heads == 64 and (257 <= tokens <= 264 or 513 <= tokens <= 600):
        bulk = 512 if tokens > 512 else 256
        splits = 2 if tokens > 560 else 8 if 513 <= tokens <= 520 else 4
        workspace = torch.empty(tokens - bulk, splits, 64, 516, device=device)
        split_args = dict(args, num_splits=splits, workspace=workspace)
        split_out, split_scales = public_v41(**split_args)[:2]
        for direct, split in ((out, split_out), (scales, split_scales)):
            torch.testing.assert_close(
                direct[:bulk].view(torch.uint8), split[:bulk].view(torch.uint8)
            )
        _check_output(dequantize(split_out, split_scales)[bulk:], expected[bulk:])
    elif heads == 64 and tokens == 601:
        workspace = torch.empty(tokens - 512, 2, 64, 516, device=device)
        with _raises(RuntimeError, match="workspace"):
            public_v41(**args, num_splits=2, workspace=workspace)

    plan = None
    direct = heads == 64 and (
        144 <= tokens <= 256 or 265 <= tokens <= 512 or tokens > 768
    )
    if heads == 64:
        pool = (args["unified_kv"], args["unified_kv_scale"])
        ring = (args["kv"], args["kv_scale"])
        inputs = (args["kv_indices_prefix"], args["kv_indices_extend"])
        supported = FusedAttentionTailPlan.is_supported
        assert supported(args["q"], pool, ring, *inputs) == (not direct)
        if tokens == 528:
            raw_pool = (pool[0].view(torch.uint8), pool[1])
            raw_ring = (ring[0].view(torch.uint8), ring[1])
            assert not supported(args["q"], raw_pool, ring, *inputs)
            assert not supported(args["q"], pool, raw_ring, *inputs)
            for key, value in (("unified_kv", raw_pool[0]), ("kv", raw_ring[0])):
                with _raises(RuntimeError, match="expected FP8 values"):
                    public_v41(**dict(args, **{key: value}))
            args["kv_scale"] = ring[1].view(torch.uint8)
            assert supported(args["q"], pool, (ring[0], args["kv_scale"]), *inputs)
        assert not supported(args["q"], pool, None, *inputs)
        assert not supported(args["q"], pool, (ring[0][::2], ring[1][::2]), *inputs)
        if direct:
            with _raises(ValueError, match="unsupported H64 tail plan size"):
                FusedAttentionTailPlan(prefix, extend)
        else:
            plan = FusedAttentionTailPlan(prefix, extend)
        if 521 <= tokens <= 640:
            # Staged workers consume one whole query first, including padded queries.
            workers = 512
            offset = tokens - workers
            count = plan.metadata[offset].item()
            assert tokens <= count <= 2 * workers
            records = plan.metadata[offset + 1 : offset + 1 + count].tolist()
            assert sorted(records[:workers]) == list(range(workers))
            # Workers with second jobs should start with the shortest buckets.
            tiles = ((prefix.diff() + 31) // 32 + (extend.diff() + 31) // 32).tolist()
            buckets = [min(7, tiles[q] // 3) for q in records[:workers]]
            assert buckets == sorted(buckets)
            # Check every part, including both sides of the 64-lane boundary.
            expected_tail = []
            for q in range(workers, tokens):
                if tiles[q] < 6:
                    expected_tail.append(q)
                else:
                    expected_tail.extend(~(q * 8 + part) for part in range(plan.splits))
            assert records[workers:] == expected_tail
    replay = torch.cuda.CUDAGraph()
    with torch.cuda.graph(replay):
        if plan is not None:
            plan.update(prefix, extend)
        graph_out, graph_scale, _ = public_v41(**args, tail_plan=plan)

    for prefix_end, extend_end, last_expected in (
        (*ends, expected[-1:]),
        (short_prefix_end, short_extend_end, short_expected),
        (prefix[-2:-1], extend[-2:-1], torch.zeros_like(short_expected)),
        (*ends, expected[-1:]),
    ):
        prefix[-1:].copy_(prefix_end)
        extend[-1:].copy_(extend_end)
        replay.replay()
        if direct:
            # Ordinary replay reads live CSR without a preparation node.
            ordinary = public_v41(**args)[:2]
            for captured, eager in zip((graph_out, graph_scale), ordinary):
                assert torch.equal(captured.view(torch.uint8), eager.view(torch.uint8))
        actual = dequantize(graph_out, graph_scale)
        _check_output(actual[:-1], expected[:-1])
        _check_output(actual[-1:], last_expected)

    if tokens in (641, 768):
        prefix.zero_()
        extend.zero_()
        replay.replay()
        actual = dequantize(graph_out, graph_scale)
        torch.testing.assert_close(actual, torch.zeros_like(actual), rtol=0, atol=0)

        prefix.copy_(full_prefix)
        extend.copy_(full_extend)
        replay.replay()
        _check_output(dequantize(graph_out, graph_scale), full_expected)


def check_prefill_address_width(wide_view, rows, tokens, heads=64, topk=1024):
    row_stride = 2**30 + 4
    kwargs = {}
    for key in ("unified_kv", "unified_kv_scale", "kv", "kv_scale"):
        scale = key.endswith("scale")
        width = 16 if scale else 512
        if key == wide_view:
            storage = torch.empty(
                (rows - 1) * row_stride + width, device="cuda", dtype=torch.uint8
            )
            storage[:528] = 0
            view = storage.as_strided((rows, width), (row_stride, 1))
        else:
            view = torch.empty(rows, width, device="cuda", dtype=torch.uint8)
        view.fill_(127 if scale else 56)
        kwargs[key] = view.view(torch.float8_e8m0fnu if scale else torch.float8_e4m3fn)
    for source, count in (("prefix", topk), ("extend", 128)):
        kwargs[f"kv_indices_{source}"] = torch.full(
            (tokens * count,), rows - 1, device="cuda", dtype=torch.int32
        )
        kwargs[f"kv_indptr_{source}"] = (
            torch.arange(tokens + 1, device="cuda", dtype=torch.int32) * count
        )
    q = torch.zeros(tokens, heads, 512, device="cuda", dtype=torch.bfloat16)
    kwargs.update(
        q=q,
        q_is_rotated=True,
        cos=torch.ones(1, 32, device="cuda", dtype=torch.bfloat16),
        sin=torch.zeros(1, 32, device="cuda", dtype=torch.bfloat16),
        positions=torch.zeros(tokens, device="cuda", dtype=torch.int32),
    )
    out = fused_v41(**kwargs)
    _check_output(dequantize(*out[:2]), torch.ones_like(q, dtype=torch.float32))
    torch.testing.assert_close(
        dequantize(*out[:2]), torch.ones_like(q, dtype=torch.float32), rtol=0, atol=0
    )


def check_q_16byte_storage_offset(api, heads, q_norm):
    if api == "two_source":
        kwargs, _ = two_source_inputs(
            heads, "padded", "norm" if q_norm else "raw", wide=True
        )
        q = kwargs["q"]
        kwargs.update(
            max_logits=torch.empty(q.shape[:2], device=q.device),
            lse=torch.empty(q.shape[:2], device=q.device),
        )
    else:
        args, kwargs, _, _, sink = make_bf16_inputs(heads)
        q = args[0]
        kwargs.update(
            attn_sink=sink,
            q_is_rotated=False,
            q_norm=q_norm,
            norm_eps=0.125,
        )

    def run(query, buffers=None):
        call = dict(kwargs)
        call.update(buffers or {})
        if api == "two_source":
            call["q"] = query
            return fused_v41(**call)
        return fused_norm_rope_attn_rope_cast_bf16(query, *args[1:], **call)

    expected = tuple(x.clone() for x in run(q))
    storage = torch.full((q.numel() + 16,), 3.0, device=q.device, dtype=q.dtype)
    query = storage[8:-8].view_as(q).copy_(q)
    assert query.is_contiguous() and query.data_ptr() % 32 == 16
    actual = run(query)
    buffers = dict(zip(("out", "out_scale", "max_logits", "lse"), actual))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(query, buffers)
    for replay in (False, True):
        if replay:
            for value in actual:
                value.view(torch.uint8).fill_(255)
            graph.replay()
        for value, ref in zip(actual, expected):
            torch.testing.assert_close(
                value.view(torch.uint8), ref.view(torch.uint8), rtol=0, atol=0
            )
        assert torch.all(storage[:8] == 3) and torch.all(storage[-8:] == 3)
        torch.testing.assert_close(query, q, rtol=0, atol=0)


def check_softmax_scale_base2_range_and_error_recovery(api, direct):
    args = simple_inputs(tokens=1, heads=64)
    q, pool, _ids, ptr, cos, sin, pos = args
    if api == "two_source":
        pool = pack_rows(*quantize_fp8(pool)).flatten()
        kwargs = {
            "q": q,
            "unified_kv": pool[:512].view(torch.float8_e4m3fn).view(1, 512),
            "unified_kv_scale": pool[512:].view(torch.float8_e8m0fnu).view(1, 16),
            "kv_indices_prefix": torch.zeros(1, device=q.device, dtype=torch.int32),
            "kv_indptr_prefix": ptr,
            "kv": None,
            "kv_scale": None,
            "kv_indices_extend": None,
            "kv_indptr_extend": None,
            "attn_sink": None,
            "cos": cos,
            "sin": sin,
            "positions": pos,
            "q_is_rotated": True,
            "q_norm": False,
            "norm_eps": 1e-06,
            "max_logits": torch.empty(q.shape[:2], device=q.device),
            "lse": torch.empty(q.shape[:2], device=q.device),
        }
        out = fused_v41(**kwargs)
        kwargs.update(
            out=out[0], out_scale=out[1].view(torch.uint8) if direct else out[1]
        )

        def run(scale):
            if direct:
                fused_v41_fwd(**kwargs, softmax_scale=scale)
            else:
                fused_v41(**kwargs, softmax_scale=scale)

    else:
        out = fused_norm_rope_attn_rope_cast_bf16(*args)
        buffers = dict(zip(("out", "out_scale", "max_logits", "lse"), out))

        def run(scale):
            if direct:
                fused_norm_rope_attn_rope_cast_fwd(
                    *args, *out, None, None, None, None, scale, True
                )
            else:
                fused_norm_rope_attn_rope_cast_bf16(
                    *args, **buffers, softmax_scale=scale
                )

    run(2e38)
    _check_output(dequantize(*out[:2]), torch.ones_like(dequantize(*out[:2])))
    torch.testing.assert_close(out[2], torch.zeros_like(out[2]), rtol=0, atol=0)
    torch.testing.assert_close(out[3], torch.zeros_like(out[3]), rtol=0, atol=0)
    for scale in (3e38, torch.finfo(torch.float32).max):
        with _raises(RuntimeError, match="softmax_scale.*base-2"):
            run(scale)
        run(2e38)
        _check_output(dequantize(*out[:2]), torch.ones_like(dequantize(*out[:2])))


def check_public_api_has_no_debug_output(api):
    import inspect

    args = simple_inputs()
    debug = torch.empty_like(args[0], dtype=torch.float32)
    if api == "two_source":
        kwargs, _ = two_source_inputs()
        fn, positional = public_v41, ()
    elif api == "bf16":
        args[1] = torch.ones(1, 512, device="cuda", dtype=torch.bfloat16)
        args[2] = torch.zeros(1, device="cuda", dtype=torch.int32)
        fn, positional, kwargs = public_bf16, args, {}
    else:
        fn, positional, kwargs = public_bf16, args, {}
    assert "debug_out" not in inspect.signature(fn).parameters
    assert "q_scale" not in inspect.signature(fn).parameters
    import importlib

    module = importlib.import_module("aiter.ops.fused_norm_rope_attn_rope_cast")
    for entry in (fused_v41_fwd, fused_norm_rope_attn_rope_cast_fwd):
        assert "debug_out" not in inspect.signature(entry).parameters
    assert not hasattr(module, "_fused_norm_rope_attn_rope_cast_with_debug")
    assert not hasattr(module, "fused_norm_rope_attn_rope_cast_legacy")
    assert not hasattr(module, "_fused_norm_rope_attn_rope_cast_legacy_fwd")
    with _raises(TypeError, match="debug_out"):
        fn(*positional, **kwargs, debug_out=debug)
    assert not hasattr(aiter, "fused_norm_rope_attn_rope_cast_fwd")
    assert not hasattr(aiter, "fused_norm_rope_attn_rope_cast_legacy_fwd")
    assert not hasattr(aiter, "_fused_norm_rope_attn_rope_cast_with_debug")


def make_benchmark_inputs(
    batch, heads, topk, window, pool_rows, dtype, mode, stage, layout
):
    torch.manual_seed(8801 + batch + heads + topk + window)
    extend_rows = batch * window if stage == "decode" else batch
    caches = []
    for rows in (pool_rows, extend_rows):
        values, scales = quantize_fp8(
            torch.randn(rows, 512, device="cuda", dtype=dtype) * 0.25
        )
        if layout == "interleaved":
            packed = pack_rows(values, scales)
            values = packed[:, :512].view(torch.float8_e4m3fn)
            scales = packed[:, 512:]
        caches.append((values, scales.view(torch.float8_e8m0fnu)))
    main_rows = pool_rows - window if stage == "prefill" else pool_rows
    if topk > main_rows:
        raise ValueError("topk must fit the prefix pool excluding the prefill SWA ring")
    prefix_ids = torch.stack(
        [torch.randperm(main_rows, device="cuda")[:topk] for _ in range(batch)]
    ).int()
    token = torch.arange(batch, device="cuda", dtype=torch.int32)
    columns = torch.arange(window, device="cuda", dtype=torch.int32)
    prefix_lengths = torch.full_like(token, topk)
    if stage == "decode":
        extend_ids = (
            token[:, None] * window + (columns + 37) % max(window, 1)
        ).flatten()
        lengths = torch.full_like(token, window)
    else:
        old_lengths = (window - 1 - token).clamp_min(0)
        old_begin = pool_rows + token - window + 1
        old_ids = pool_rows - window + (old_begin[:, None] + columns) % max(window, 1)
        prefix_ids = torch.cat((prefix_ids, old_ids), dim=1)[
            torch.cat(
                (
                    torch.ones_like(prefix_ids, dtype=torch.bool),
                    columns < old_lengths[:, None],
                ),
                dim=1,
            )
        ]
        prefix_lengths += old_lengths
        lengths = (token + 1).clamp_max(window)
        extend_ids = (token[:, None] - lengths[:, None] + 1 + columns)[
            columns < lengths[:, None]
        ]
    extend_ptr = torch.cat(
        (torch.zeros(1, device="cuda", dtype=torch.int32), lengths.cumsum(0).int())
    )
    q = torch.randn(batch, heads, 512, device="cuda", dtype=dtype) * 0.125
    angles = torch.randn(batch, 32, device="cuda")
    cos, sin = (angles.cos().bfloat16(), angles.sin().bfloat16())
    if mode in ("rotated",):
        q = rotate(q, cos, sin, token).bfloat16()
    sink = torch.linspace(-2, 2, heads, device="cuda")
    sink[::11] = -torch.inf
    return {
        "q": q,
        "unified_kv": caches[0][0],
        "unified_kv_scale": caches[0][1],
        "kv_indices_prefix": prefix_ids.flatten(),
        "kv_indptr_prefix": torch.cat(
            (
                torch.zeros(1, device="cuda", dtype=torch.int32),
                prefix_lengths.cumsum(0).int(),
            )
        ),
        "kv": caches[1][0],
        "kv_scale": caches[1][1],
        "kv_indices_extend": extend_ids,
        "kv_indptr_extend": extend_ptr,
        "cos": cos,
        "sin": sin,
        "positions": token,
        "attn_sink": sink,
        "q_is_rotated": mode in ("rotated",),
        "q_norm": mode == "norm",
    }


def run_torch(args):
    """Independent FP32 attention oracle; BF16 rounding follows the op contract.

    Reconstruct each source from its CSR and process every query in bounded
    chunks, so large-T sweeps do not materialize [T,H,topk] attention scores.
    This reference is never timed.
    """
    q = args["q"]
    if args["q_norm"]:
        q = (
            q.float() * torch.rsqrt(q.float().square().mean(-1, keepdim=True) + 1e-06)
        ).bfloat16()
    if not args["q_is_rotated"]:
        q = rotate(q, args["cos"], args["sin"], args["positions"]).bfloat16()
    values, scales = quantize_fp8(q)
    qref = (
        values.float() * torch.exp2(scales.float() - 127).repeat_interleave(32, -1)
    ).reshape_as(q)
    sources = []
    for name, value_key, scale_key in (
        ("prefix", "unified_kv", "unified_kv_scale"),
        ("extend", "kv", "kv_scale"),
    ):
        decoded = args[value_key].float() * args[scale_key].float().repeat_interleave(
            32, -1
        )
        ptr = args[f"kv_indptr_{name}"].cpu().tolist()
        sources.append((decoded, args[f"kv_indices_{name}"], ptr))
    expected = torch.empty_like(q, dtype=dtypes.fp32)
    for start in range(0, q.shape[0], 32):
        end = min(start + 32, q.shape[0])
        chunks, masks = ([], [])
        for decoded, indices, ptr in sources:
            lengths = torch.tensor(
                [ptr[i + 1] - ptr[i] for i in range(start, end)], device=q.device
            )
            width = max(ptr[i + 1] - ptr[i] for i in range(start, end))
            if width == 0:
                continue
            columns = torch.arange(width, device=q.device)
            mask = columns < lengths[:, None]
            offsets = torch.tensor(ptr[start:end], device=q.device)[:, None] + columns
            ids = indices[offsets.masked_fill(~mask, 0)].long()
            chunks.append(decoded[ids])
            masks.append(mask)
        kv = torch.cat(chunks, dim=1)
        mask = torch.cat(masks, dim=1)
        logits = qref[start:end] @ kv.transpose(1, 2) * 512 ** (-0.5)
        logits.masked_fill_(~mask[:, None, :], -torch.inf)
        sink = args["attn_sink"][None, :, None].expand(end - start, -1, -1)
        probabilities = torch.cat((logits, sink), dim=-1).softmax(-1)[..., :-1]
        attention = (probabilities @ kv).bfloat16()
        expected[start:end] = rotate(
            attention,
            args["cos"],
            args["sin"],
            args["positions"][start:end],
            inverse=True,
        )
    return expected


@benchmark()
@benchmark()
def test_fused_norm_rope_attn_rope_cast(
    batch, heads, topk, window, pool_rows, dtype, mode, stage, layout, splits
):
    args = make_benchmark_inputs(
        batch, heads, topk, window, pool_rows, dtype, mode, stage, layout
    )
    args["num_splits"] = splits
    args["out"] = torch.empty(
        batch, heads // 8, 4096, device="cuda", dtype=torch.float8_e4m3fn
    )
    args["out_scale"] = torch.empty(
        batch, heads // 8, 128, device="cuda", dtype=torch.float8_e8m0fnu
    )
    if splits > 1:
        args["workspace"] = torch.empty(
            batch, splits, heads, 516, device="cuda", dtype=dtypes.fp32
        )
    ref = run_torch(args)
    candidates = {"fused": lambda: public_v41(**args)}
    selected_rows = (
        args["kv_indices_prefix"].numel() + args["kv_indices_extend"].numel()
    )
    assert selected_rows == batch * (topk + window)
    flops = 4 * heads * 512 * selected_rows
    nbytes = sum(
        (
            args[indices].numel()
            * (512 * args[values].element_size() + 16 * args[scales].element_size())
            for indices, values, scales in (
                ("kv_indices_prefix", "unified_kv", "unified_kv_scale"),
                ("kv_indices_extend", "kv", "kv_scale"),
            )
        )
    )
    for key in (
        "q",
        "kv_indices_prefix",
        "kv_indptr_prefix",
        "kv_indices_extend",
        "kv_indptr_extend",
        "cos",
        "sin",
        "positions",
        "attn_sink",
        "out",
        "out_scale",
    ):
        tensor = args[key]
        if tensor is not None:
            nbytes += tensor.numel() * tensor.element_size()
    ret = {"gfx": get_gfx_runtime_for_device()}
    for name, fn in candidates.items():
        out, us = run_perftest(fn, testGraph=True, num_rotate_args=1)
        actual = dequantize(*out[:2]).to(dtypes.fp32)
        err = checkAllclose(
            ref.to(dtypes.fp32),
            actual,
            rtol=0.02,
            atol=0.008,
            tol_err_ratio=0,
            msg=f"{name}: dequantized output",
        )
        assert err == 0, f"{name}: output exceeds reference tolerance"
        assert float((actual - ref).norm() / ref.norm().clamp_min(1e-30)) < 0.035
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1000000.0
        ret[f"{name} TB/s"] = nbytes / us / 1000000.0
        ret[f"{name} err"] = err
    return ret


def check_norm_subnormal_products(api, heads, tokens, splits, capacity):
    q_value, epsilon = (2.0 ** (-64), 2.0 ** (-126))
    scalar = torch.tensor(q_value, dtype=torch.float32, device="cpu")
    normalized = float((scalar * torch.rsqrt(scalar.square() + epsilon)).bfloat16())
    assert normalized == 0.447265625
    q = torch.full((tokens, heads, 512), q_value, dtype=torch.bfloat16, device="cuda")
    kv = torch.arange(3, device="cuda").bfloat16()[:, None].expand(-1, 512).contiguous()
    packed = pack_rows(*quantize_fp8(kv))
    cos = torch.ones(1, 32, device="cuda", dtype=torch.bfloat16)
    sin = torch.zeros_like(cos)
    pos = torch.zeros(tokens, device="cuda", dtype=torch.int32)
    if api == "two_source":
        indices = torch.full(
            (tokens * (capacity - 1),), -1, device="cuda", dtype=torch.int32
        )
        indices[: tokens * 2] = torch.tensor(
            [0, 1], device="cuda", dtype=torch.int32
        ).repeat(tokens)
        kwargs = {
            "unified_kv": packed[:2, :512].view(torch.float8_e4m3fn),
            "unified_kv_scale": packed[:2, 512:],
            "kv_indices_prefix": indices,
            "kv_indptr_prefix": torch.arange(
                tokens + 1, device="cuda", dtype=torch.int32
            )
            * 2,
            "kv": packed[2:, :512].view(torch.float8_e4m3fn),
            "kv_scale": packed[2:, 512:],
            "kv_indices_extend": torch.zeros(tokens, device="cuda", dtype=torch.int32),
            "kv_indptr_extend": torch.arange(
                tokens + 1, device="cuda", dtype=torch.int32
            ),
            "num_splits": splits,
            "cos": cos,
            "sin": sin,
            "positions": pos,
            "softmax_scale": 1 / 512,
            "q_is_rotated": False,
        }

        def run(query, norm):
            return fused_v41(q=query, **kwargs, q_norm=norm, norm_eps=epsilon)

    else:
        ids = torch.arange(3, device="cuda", dtype=torch.int32).repeat(tokens)
        pool = kv
        ptr = torch.arange(tokens + 1, device="cuda", dtype=torch.int32) * 3

        def run(query, norm):
            return fused_norm_rope_attn_rope_cast_bf16(
                query,
                pool,
                ids,
                ptr,
                cos,
                sin,
                pos,
                q_norm=norm,
                norm_eps=epsilon,
                q_is_rotated=False,
                softmax_scale=1 / 512,
            )

    result = run(q, True)
    reference = run(torch.full_like(q, normalized), False)
    torch.testing.assert_close(
        dequantize(*result[:2]), dequantize(*reference[:2]), rtol=0, atol=0
    )


def check_csr_capacity_limit(api, source):
    limit = (2**31 - 1) // 2 - 256
    if api == "two_source":
        kwargs, _ = two_source_inputs(mode="raw")
        key = "kv_indices_" + source
        saved = kwargs[key]

        def run(indices):
            kwargs[key] = indices
            return fused_v41(**kwargs)

    else:
        args = simple_inputs()
        if api == "bf16":
            args[1] = torch.ones(1, 512, device="cuda", dtype=torch.bfloat16)
            args[2] = args[2].int().zero_()
        kwargs = {}
        if source == "extend":
            kwargs.update(
                extend_kv=torch.ones(1, 512, device="cuda", dtype=torch.bfloat16),
                extend=torch.zeros(1, device="cuda", dtype=torch.int32),
                extend_indptr=torch.tensor([0, 1], device="cuda", dtype=torch.int32),
            )
        saved = args[2] if source == "prefix" else kwargs["extend"]

        def run(indices):
            if source == "prefix":
                args[2] = indices
            else:
                kwargs["extend"] = indices
            return fused_norm_rope_attn_rope_cast_bf16(*args, **kwargs)

    for capacity in (limit + 1, 2**31 - 1):
        with _raises(RuntimeError, match="CSR capacity exceeds"):
            run(saved[:1].expand(capacity))
    with _raises(RuntimeError, match="wrong shape or strides"):
        run(saved[:1].expand(limit))
    run(saved)


def check_split_optional_statistics(heads, mode, splits, valid_indices):
    kwargs, (expected, mx, lse) = two_source_inputs(
        heads, "padded", mode, True, True, valid_indices
    )
    tokens = kwargs["q"].shape[0]
    workspace = torch.empty(tokens, splits, heads, 516, device="cuda")
    kwargs.update(num_splits=splits, workspace=workspace)
    for option in ("output", "max_logits", "lse"):
        call = dict(kwargs)
        if option != "output":
            call[option] = torch.empty_like(mx)
        actual = fused_v41(**call)
        error = (dequantize(*actual[:2]) - expected).norm() / expected.norm()
        assert float(error) < 0.035
        if option == "max_logits":
            torch.testing.assert_close(actual[2], mx, rtol=1e-4, atol=3e-5)
        elif option == "lse":
            torch.testing.assert_close(actual[3], lse, rtol=1e-4, atol=3e-5)
        call.update(out=actual[0], out_scale=actual[1])
        outputs = [x for x in actual if x is not None]
        references = [x.clone() for x in outputs]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fused_v41(**call)
        for _ in range(2):
            for x in [workspace, *outputs]:
                x.view(torch.uint8).fill_(255)
            graph.replay()
            for x, ref in zip(outputs, references):
                torch.testing.assert_close(
                    x.view(torch.uint8), ref.view(torch.uint8), rtol=0, atol=0
                )


def check_decode_small_grid_output(heads, mode, splits, valid_indices):
    kwargs, (expected, _, _) = two_source_inputs(
        heads, "padded", mode, True, True, valid_indices
    )
    for key in ("q", "positions"):
        if kwargs[key] is not None:
            kwargs[key] = kwargs[key][:1]
    for source in ("prefix", "extend"):
        kwargs[f"kv_indptr_{source}"] = kwargs[f"kv_indptr_{source}"][:2]
    expected = expected[:1]
    workspace = (
        torch.full((1, splits, heads, 516), torch.nan, device="cuda")
        if splits > 1
        else None
    )
    kwargs.update(num_splits=splits, workspace=workspace)
    actual = fused_v41(**kwargs)
    error = (dequantize(*actual[:2]) - expected).norm() / expected.norm().clamp_min(
        1e-30
    )
    assert float(error) < 0.035
    kwargs.update(out=actual[0], out_scale=actual[1])
    refs = [x.clone() for x in actual[:2]]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fused_v41(**kwargs)
    for _ in range(3):
        for x in actual[:2]:
            x.view(torch.uint8).fill_(255)
        if workspace is not None:
            workspace.fill_(torch.nan)
        graph.replay()
        for x, ref in zip(actual[:2], refs):
            torch.testing.assert_close(
                x.view(torch.uint8), ref.view(torch.uint8), rtol=0, atol=0
            )


def check_small_head_causal_prefill(heads, mode, splits):
    check_two_source_h64_causal_prefill(160, 512, mode, heads, splits, True)


def check_h32_split_head_tile_boundary(tokens, splits, mode):
    check_two_source_h64_causal_prefill(tokens, 512, mode, 32, splits)


def check_h32_short_list_capacity(tokens, capacity, mode, layout):
    # The same CSR rows must be valid on both sides of the source-loop policy.
    _check_shared_kv_wave_boundary(
        tokens,
        mode,
        False,
        32,
        capacity,
        layout,
        exercise_common=True,
        splits=1,
    )


def check_h32_output_only_split_replay(tokens, splits, mode, layout, with_sink):
    # Cover both sides of the wave reducer's CTA gate and all new split counts.
    _check_shared_kv_wave_boundary(
        tokens,
        mode,
        False,
        32,
        2176,
        layout,
        splits=splits,
        output_only=True,
        with_sink=with_sink,
    )


def check_h16_long_list_auto_split(tokens, topk, mode):
    # Exercise the long-list policy with dense output/max/LSE checks around
    # the grid and allocated-row boundaries, including normalized raw Q.
    check_two_source_h64_causal_prefill(tokens, topk, mode, 16, 0)


def check_h32_auto_split_boundary(tokens, mode):
    check_two_source_h64_causal_prefill(tokens, 2048, mode, 32, 0)


def check_small_head_split_storage(heads, mode, splits):
    kwargs, (expected, mx, lse) = two_source_inputs(
        heads, "padded", mode, True, True, True
    )
    guards = []

    def buffer(shape, dtype, offset):
        count = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
        storage = torch.full(
            (offset + count + 16,), 90, device="cuda", dtype=torch.uint8
        )
        guards.append((storage, offset, count))
        return storage[offset : offset + count].view(dtype).reshape(shape)

    q = kwargs["q"]
    view = buffer(q.shape, q.dtype, 16)
    view.copy_(q)
    kwargs["q"] = view
    t = q.shape[0]
    kwargs.update(
        num_splits=splits,
        out=buffer((t, heads // 8, 4096), torch.float8_e4m3fn, 16),
        out_scale=buffer((t, heads // 8, 128), torch.float8_e8m0fnu, 1),
        max_logits=buffer((t, heads), torch.float32, 4),
        lse=buffer((t, heads), torch.float32, 4),
    )
    if splits > 1:
        kwargs["workspace"] = buffer((t, splits, heads, 516), torch.float32, 16)
        kwargs["workspace"].fill_(torch.nan)
    for auxiliary in (True, False):
        if not auxiliary:
            for name in ("max_logits", "lse"):
                kwargs.pop(name)
        if splits > 1:
            kwargs["workspace"].fill_(torch.nan)
        out = fused_v41(**kwargs)
        if auxiliary:
            _check_output(dequantize(*out[:2]), expected)
            torch.testing.assert_close(out[2], mx, rtol=0.0001, atol=3e-05)
            torch.testing.assert_close(out[3], lse, rtol=0.0001, atol=3e-05)
        assert float((dequantize(*out[:2]) - expected).norm() / expected.norm()) < 0.035
        for storage, offset, count in guards:
            assert bool((storage[:offset] == 90).all())
            assert bool((storage[offset + count :] == 90).all())


def check_public_outputs_and_lse(api, heads, mode):
    if api == "two_source":
        fn = public_v41
        kwargs, _ = two_source_inputs(heads, "padded", mode, True, True, True)
        args = ()
        shape = kwargs["q"].shape[:2]
        reference = fused_v41(
            **kwargs,
            max_logits=torch.empty(shape, device="cuda"),
            lse=torch.empty(shape, device="cuda"),
        )
    else:
        args = simple_inputs(heads=heads)
        args[0].normal_()
        args[2].zero_()
        kwargs = {"q_is_rotated": mode == "rotated", "q_norm": mode == "norm"}
        fn = public_bf16
        if api == "bf16":
            args = (
                args[0],
                torch.randn(4, 512, device="cuda", dtype=torch.bfloat16),
                torch.tensor([0], device="cuda", dtype=torch.int32),
                torch.tensor([0, 1], device="cuda", dtype=torch.int32),
                *args[4:],
            )
            fn = public_bf16
        shape = args[0].shape[:2]
        reference = fused_norm_rope_attn_rope_cast_bf16(*args, **kwargs)
    for supplied in (False, True):
        lse = torch.full(shape, torch.nan, device="cuda") if supplied else None
        output = fn(*args, **kwargs, lse=lse)
        assert len(output) == 3
        for actual, expected in zip(output[:2], reference[:2]):
            torch.testing.assert_close(
                actual.view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0
            )
        if supplied:
            assert output[2] is lse
        if api == "two_source" and not supplied:
            assert output[2] is None
        else:
            torch.testing.assert_close(output[2], reference[3], rtol=1e-4, atol=3e-5)
    with _raises(TypeError, match="max_logits"):
        fn(*args, **kwargs, max_logits=None)


def check_optional_lse_reducer(heads, tokens, splits, mode):
    kwargs, (_, _, dense_lse) = two_source_inputs(heads, "padded", mode, True)
    original_tokens = kwargs["q"].shape[0]
    row = torch.arange(tokens, device="cuda") % original_tokens
    for name in ("q", "positions"):
        if kwargs.get(name) is not None:
            value = kwargs[name]
            kwargs[name] = (
                value.view(torch.uint8).index_select(0, row).view(value.dtype)
                if value.element_size() == 1
                else value.index_select(0, row)
            )
    for source in ("prefix", "extend"):
        ptr_name, ids_name = ("kv_indptr_" + source, "kv_indices_" + source)
        ptr = kwargs[ptr_name].cpu().tolist()
        rows = [
            kwargs[ids_name][ptr[t % original_tokens] : ptr[t % original_tokens + 1]]
            for t in range(tokens)
        ]
        kwargs[ids_name], kwargs[ptr_name] = csr(rows, torch.int32, 2**31 - 1)
    kwargs["attn_sink"] = kwargs["attn_sink"].clone()
    kwargs["attn_sink"][0] = 1000.0
    kwargs["attn_sink"][1] = -1000.0
    kwargs["num_splits"] = splits
    expected_lse = dense_lse.index_select(0, row)
    reference = fused_v41(
        **kwargs,
        max_logits=torch.empty_like(expected_lse),
        lse=torch.empty_like(expected_lse),
    )
    lse = torch.full_like(expected_lse, torch.nan)
    result = public_v41(**kwargs, lse=lse)
    assert result[2] is lse
    _check_output(dequantize(*result[:2]), dequantize(*reference[:2]))
    torch.testing.assert_close(lse, expected_lse, rtol=0.0001, atol=3e-05)
    if tokens == 32 and mode == "raw" and (splits in (4, 5, 7)):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            public_v41(**kwargs, out=result[0], out_scale=result[1], lse=lse)
        lse.fill_(torch.nan)
        graph.replay()
        torch.testing.assert_close(lse, expected_lse, rtol=0.0001, atol=3e-05)


def check_h64_short_split_boundary(tokens, prefix_rows, extend_rows, mode, splits):
    torch.manual_seed(31415)
    heads = 64
    values, scales = quantize_fp8(
        torch.randn(10, 512, device="cuda", dtype=torch.bfloat16) * 0.25
    )
    packed = pack_rows(values, scales)
    q = torch.randn(tokens, heads, 512, device="cuda", dtype=torch.bfloat16) * 0.125
    angles = torch.randn(7, 32, device="cuda")
    cos, sin = (angles.cos().bfloat16(), angles.sin().bfloat16())
    positions = torch.arange(tokens, device="cuda", dtype=torch.int32) % 7
    pids = torch.arange(tokens * prefix_rows, device="cuda", dtype=torch.int32) % 5
    eids = torch.arange(tokens * extend_rows, device="cuda", dtype=torch.int32) % 5
    pp = torch.arange(tokens + 1, device="cuda", dtype=torch.int32) * prefix_rows
    ep = torch.arange(tokens + 1, device="cuda", dtype=torch.int32) * extend_rows
    sink = torch.linspace(-2, 2, heads, device="cuda")
    sink[::11] = -torch.inf
    reference_q = q
    if mode == "norm":
        reference_q = (
            q.float() * torch.rsqrt(q.float().square().mean(-1, keepdim=True) + 0.125)
        ).bfloat16()
    query = q
    kwargs = {
        "q": query,
        "unified_kv": packed[:5, :512].view(torch.float8_e4m3fn),
        "unified_kv_scale": packed[:5, 512:].view(torch.float8_e8m0fnu),
        "kv_indices_prefix": pids,
        "kv_indptr_prefix": pp,
        "kv": packed[5:, :512].view(torch.float8_e4m3fn),
        "kv_scale": packed[5:, 512:].view(torch.float8_e8m0fnu),
        "kv_indices_extend": eids,
        "kv_indptr_extend": ep,
        "cos": cos,
        "sin": sin,
        "positions": positions,
        "attn_sink": sink,
        "q_is_rotated": False,
        "q_norm": mode == "norm",
        "norm_eps": 0.125,
        "num_splits": splits,
    }
    probes = [0, tokens // 2, tokens - 1]
    rows = [
        torch.cat(
            (pids[int(pp[t]) : int(pp[t + 1])], eids[int(ep[t]) : int(ep[t + 1])] + 5)
        )
        for t in probes
    ]
    decoded = (
        values.float() * torch.exp2(scales.float() - 127).repeat_interleave(32, -1)
    ).bfloat16()
    expected, _, expected_lse = dense_fp8_qk_reference(
        reference_q[probes], decoded, rows, cos, sin, positions[probes], sink, True
    )
    for with_lse in (False, True):
        lse = torch.empty(tokens, heads, device="cuda") if with_lse else None
        result = public_v41(**kwargs, lse=lse)
        _check_output(dequantize(*result[:2])[probes], expected)
        if with_lse:
            torch.testing.assert_close(
                lse[probes], expected_lse, rtol=0.0001, atol=3e-05
            )
        buffers = {"out": result[0], "out_scale": result[1], "lse": lse}
        reference = [x.clone() for x in result if x is not None]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            public_v41(**kwargs, **buffers)
        for _ in range(2):
            for x in result:
                if x is not None:
                    x.view(torch.uint8).fill_(255)
            graph.replay()
            torch.cuda.synchronize()
            assert all(
                (
                    torch.equal(x.view(torch.uint8), y.view(torch.uint8))
                    for x, y in zip((x for x in result if x is not None), reference)
                )
            )


def check_raw_q_dtype_contract(direct):
    kwargs, _ = two_source_inputs()
    kwargs["q"] = kwargs["q"].to(torch.float8_e4m3fn)
    if direct:
        q = kwargs["q"]
        kwargs.update(
            out=torch.empty(
                (len(q), q.shape[1] // 8, 4096),
                device=q.device,
                dtype=torch.float8_e4m3fn,
            ),
            out_scale=torch.empty(
                (len(q), q.shape[1] // 8, 128),
                device=q.device,
                dtype=torch.uint8,
            ),
            max_logits=None,
            lse=None,
            softmax_scale=512**-0.5,
        )
    with _raises((ValueError, RuntimeError), match="dtype"):
        (fused_v41_fwd if direct else fused_v41)(**kwargs)


def check_public_support_query():
    kwargs, _ = two_source_inputs()
    q = kwargs["q"]
    supports = public_v41.__globals__["is_fused_norm_rope_attn_rope_cast_supported"]
    assert supports(
        q.shape[1],
        q.shape[2],
        q_dtype=q.dtype,
        cos_dtype=kwargs["cos"].dtype,
        sin_dtype=kwargs["sin"].dtype,
        rope_dim=kwargs["cos"].shape[-1] * 2,
        device=q.device,
    )
    assert not supports(64, 512, arch="gfx942")
    with patch.dict(
        supports.__globals__, {"get_gfx_runtime_for_device": lambda device: next(archs)}
    ):
        # Unindexed calls must observe a change of the current device.
        archs = iter(("gfx942", "gfx950"))
        assert not supports(32, 512, device=torch.device("cuda"))
        assert supports(32, 512, device=torch.device("cuda"))

    assert not FusedAttentionTailPlan.is_supported(
        torch.empty(264, 64, 512, dtype=torch.bfloat16, device="meta"),
        None,
        None,
        None,
        None,
    )
    # The public entry must consult the exported query before launching.
    with (
        patch.dict(
            public_v41.__globals__,
            {"is_fused_norm_rope_attn_rope_cast_supported": lambda *a, **kw: False},
        ),
        _raises(ValueError, match="two-source FP8 attention requires"),
    ):
        public_v41(**kwargs)


def check_tail_plan_tracing():
    from torch._subclasses.fake_tensor import FakeTensorMode

    from aiter.ops.fused_norm_rope_attn_rope_cast import _h64_tail_plan_layout

    _h64_tail_plan_layout.cache_clear()
    with FakeTensorMode():
        ptr = torch.empty(529, device="cuda", dtype=torch.int32)
        plan = FusedAttentionTailPlan(ptr, ptr)
        assert plan.splits == 4
        assert plan.metadata.numel() > 0
        assert plan.workspace.shape == (16, 4, 64, 516)

    def buffers(ptr):
        plan = FusedAttentionTailPlan(ptr, ptr)
        return plan.metadata, plan.workspace

    compiled = torch.compile(buffers, backend="eager", fullgraph=True)
    for tokens in (528, 641):
        ptr = torch.zeros(tokens + 1, device="cuda", dtype=torch.int32)
        for actual, expected in zip(compiled(ptr), buffers(ptr)):
            if expected is None:
                assert actual is None
            else:
                assert actual.shape == expected.shape


def _check_compiled_ring_view(q, pool, scales, prefix, extend):
    def supports(storage):
        ring = (storage[:, :512], scales[:4])
        return FusedAttentionTailPlan.is_supported(q, pool, ring, prefix, extend)

    compiled = torch.compile(supports, fullgraph=True)
    raw = torch.empty(4 * 520 + 4, device=q.device, dtype=torch.float8_e4m3fn)
    for stride, offset in ((512, 0), (512, 1), (512, 4), (516, 0), (520, 0), (512, 0)):
        view = raw[offset : offset + 4 * stride].view(4, stride)
        assert view.storage_offset() == offset
        assert supports(view) == (stride == 512 and offset % 4 == 0)
        assert compiled(view) == (stride == 512)


def _check_dynamic_ring_rows(q, pool, ring, prefix, extend):
    graphs = 0

    def count_graph(gm, _):
        nonlocal graphs
        graphs += 1
        return gm.forward

    def select(values, scales):
        if FusedAttentionTailPlan.is_supported(
            q, pool, (values, scales), prefix, extend
        ):
            return q[:1]
        return q[:0]

    compiled = torch.compile(select, backend=count_graph, fullgraph=True, dynamic=True)
    for rows in range(17, 29):
        assert compiled(ring[0][:rows], ring[1][:rows]).shape[0] == 1
    assert graphs == 1


def _check_compiled_plan_alignment(args):
    values = args["kv"]
    rows, width = values.shape
    storage = values.new_empty(rows * width + 1)
    storage[:-1].view_as(values).copy_(values)
    plan = FusedAttentionTailPlan(args["kv_indptr_prefix"], args["kv_indptr_extend"])

    def forward(storage, column):
        # Both column slices have the same shape and row stride (512).
        plane = storage.unfold(0, width + 1, width)[:, column : column + width]
        return public_v41(**dict(args, kv=plane), tail_plan=plan)

    compiled = torch.compile(forward, fullgraph=True)
    expected = public_v41(**args, tail_plan=plan)
    for actual, ref in zip(compiled(storage, 0)[:2], expected[:2]):
        torch.testing.assert_close(actual.view(torch.uint8), ref.view(torch.uint8))
    with _raises(RuntimeError, match="kv: unaligned row base"):
        compiled(storage, 1)


def _check_dynamic_h32_forward(pool, *, compact=False):
    graphs = []

    def count_graph(gm, _):
        graphs.append(gm)
        return gm.forward

    def forward(args):
        return public_v41(**args)[:2]

    compiled = torch.compile(forward, backend=count_graph, fullgraph=True, dynamic=True)
    for t in (65, 76):
        args = make_benchmark_inputs(
            t, 32, 512, 128, 1024, torch.bfloat16, "unprepared", "decode", "separate"
        )
        for plane, key in zip(pool, ("unified_kv", "unified_kv_scale")):
            plane[:1024].copy_(args[key])
            args[key] = plane[: 1024 + t] if compact else plane
        torch._dynamo.mark_dynamic(args["q"], 0, min=65, max=76)
        for actual, expected in zip(compiled(args), forward(args)):
            torch.testing.assert_close(
                actual.view(torch.uint8), expected.view(torch.uint8)
            )
    assert len(graphs) == 1


def check_wide_decode_tracing():
    from aiter.ops.fused_norm_rope_attn_rope_cast import (
        _h32_whole_tile_size,
        _matches_wide_geometry,
        _wide_decode_geometry,
    )

    rows = 2**23 + 1024
    pool = (
        torch.empty((rows, 512), device="cuda", dtype=torch.float8_e4m3fn),
        torch.empty((rows, 16), device="cuda", dtype=torch.float8_e8m0fnu),
    )
    _check_dynamic_h32_forward(pool)
    _check_dynamic_h32_forward(pool, compact=True)
    compiled_forward = torch.compile(public_v41, fullgraph=True)

    compiled_support = torch.compile(
        FusedAttentionTailPlan.is_supported, fullgraph=True
    )
    for heads, sizes in ((32, (64, 65, 128, 129)), (64, (264, 528))):
        for t in sizes:
            args = make_benchmark_inputs(
                t,
                heads,
                512,
                128,
                1024,
                torch.bfloat16,
                "unprepared",
                "decode",
                "separate",
            )
            for source, key in zip(pool, ("unified_kv", "unified_kv_scale")):
                source[:1024].copy_(args[key])
                args[key] = source
            prefix, extend = args["kv_indices_prefix"], args["kv_indices_extend"]
            if heads == 64:
                ring = args["kv"], args["kv_scale"]
                assert compiled_support(args["q"], pool, ring, prefix, extend)
                assert not compiled_support(args["q"], pool, ring, prefix[:-1], extend)
                if t == 264:
                    _check_compiled_ring_view(args["q"], pool, ring[1], prefix, extend)
                    _check_dynamic_ring_rows(args["q"], pool, ring, prefix, extend)
                    _check_compiled_plan_alignment(args)
            else:
                ring = args["kv"], args["kv_scale"]
                for prefix_delta, extend_delta in ((0, 0), (-1, 0), (0, -1)):
                    p, e = t * 512 + prefix_delta, t * 128 + extend_delta
                    selected = _h32_whole_tile_size(t) and _matches_wide_geometry(
                        t, p, e, *pool, *ring
                    )
                    assert bool(selected) == bool(
                        _wide_decode_geometry(32, t, p, e, rows, 512, 16, 512, 16)
                    )
                if t == 65:
                    raw_out_scale = torch.empty(
                        t, heads // 8, 128, dtype=torch.uint8, device="cuda"
                    )
                    with _raises(RuntimeError, match="out_scale: wrong dtype"):
                        public_v41(**args, out_scale=raw_out_scale)
                actual = compiled_forward(**args)
                expected = public_v41(**args)
                for result, ref in zip(actual[:2], expected[:2]):
                    torch.testing.assert_close(
                        result.view(torch.uint8), ref.view(torch.uint8)
                    )


def run_contract_checks():
    """Run every correctness case during the same direct invocation used by CI."""
    check_public_support_query()
    check_tail_plan_tracing()
    check_wide_decode_tracing()
    bf16_outputs = ("out", "out_scale", "max_logits", "lse")
    bf16_inputs = (
        "q",
        "kv",
        "indices",
        "indptr",
        "cos",
        "sin",
        "positions",
        "extend_kv",
        "extend",
        "extend_indptr",
        "attn_sink",
    )
    checks = [
        (check_raw_q_dtype_contract, [("direct", [False, True])]),
        (
            check_wide_decode,
            [
                (
                    "heads,tokens",
                    [
                        (32, t)
                        for t in (
                            64,
                            65,
                            128,
                            129,
                            255,
                            256,
                            257,
                            264,
                            512,
                            513,
                            528,
                            576,
                            640,
                            768,
                            769,
                        )
                    ]
                    + [(128, t) for t in (256, 257, 512, 513, 528, 576, 640, 641)]
                    + [
                        (64, t)
                        for t in (
                            144,
                            256,
                            257,
                            264,
                            265,
                            288,
                            384,
                            510,
                            512,
                            513,
                            520,
                            521,
                            528,
                            536,
                            537,
                            540,
                            560,
                            561,
                            564,
                            575,
                            576,
                            577,
                            582,
                            600,
                            601,
                            639,
                            640,
                            641,
                            768,
                            769,
                            3072,
                        )
                    ],
                ),
                ("position_dtype", [torch.int32, torch.int64]),
            ],
        ),
        (
            check_h64_short_split_boundary,
            [
                (
                    "tokens,prefix_rows,extend_rows,splits",
                    [
                        (12, 512, 128, 0),
                        (13, 512, 128, 0),
                        (16, 512, 128, 4),
                        (16, 512, 128, 5),
                        (25, 512, 128, 0),
                        (26, 512, 128, 0),
                        (32, 512, 128, 0),
                        (32, 512, 128, 5),
                        (33, 512, 128, 0),
                        (16, 511, 0, 0),
                        (16, 512, 0, 0),
                        (16, 449, 128, 0),
                        (16, 576, 128, 0),
                        (16, 639, 128, 0),
                        (16, 640, 128, 0),
                        (16, 1024, 128, 0),
                    ],
                ),
                ("mode", ["raw", "norm"]),
            ],
        ),
        (
            check_optional_lse_reducer,
            [
                ("heads", [16, 32, 64]),
                ("tokens", [16, 32, 33, 64]),
                ("splits", [2, 3, 4, 5, 7, 8, 16, 32]),
                ("mode", ["raw"]),
            ],
        ),
        (
            check_public_outputs_and_lse,
            [
                ("api", ["two_source", "bf16"]),
                ("heads", [16, 32, 64, 128]),
                ("mode", ["raw", "norm", "rotated"]),
            ],
        ),
        (
            check_public_outputs_and_lse,
            [("api", ["bf16"]), ("heads", [8]), ("mode", ["raw", "norm", "rotated"])],
        ),
        (
            check_output_quantization,
            [
                ("heads", [16, 32, 64, 128]),
                ("tokens", [4, 128, 256]),
                ("splits", [1, 2, 7]),
                ("raw", [False, True]),
            ],
        ),
        (
            check_fp8_explicit_workspace,
            [
                ("heads", [16, 32, 64, 128]),
                ("mode", ["raw", "norm"]),
                ("splits", [2, 7]),
            ],
        ),
        (
            check_h32_short_list_capacity,
            [
                ("tokens", [128, 256, 1024]),
                ("capacity", [1023, 1024, 1025]),
                ("mode", ["raw", "rotated", "norm"]),
                ("layout", ["separate", "interleaved", "padded"]),
            ],
        ),
        (
            check_h32_output_only_split_replay,
            [
                ("tokens", [15, 16, 36, 48, 80, 127, 128]),
                ("splits", [2, 3, 5, 7]),
                ("mode", ["raw", "norm"]),
                ("layout", ["interleaved", "padded"]),
                ("with_sink", [False, True]),
            ],
        ),
        (
            check_h16_long_list_auto_split,
            [
                ("mode", ["raw", "norm"]),
                (
                    "tokens,topk",
                    [
                        (63, 2048),
                        (64, 2048),
                        (65, 2048),
                        (127, 2048),
                        (128, 2048),
                        (129, 2048),
                        (255, 2048),
                        (256, 2048),
                        (257, 2048),
                        (128, 1919),
                        (128, 1920),
                        (256, 1919),
                        (256, 1920),
                        (256, 4096),
                    ],
                ),
            ],
        ),
        (
            check_h32_auto_split_boundary,
            [
                ("mode", ["raw", "norm"]),
                ("tokens", [17, 24, 31, 32, 33, 48, 64, 65, 80]),
            ],
        ),
        (
            check_h32_split_head_tile_boundary,
            [
                ("mode", ["raw", "norm"]),
                ("tokens,splits", [(64, 2), (65, 2), (32, 4), (33, 4)]),
            ],
        ),
        (
            check_decode_small_grid_output,
            [
                ("heads", [64, 128]),
                ("mode", ["raw", "norm"]),
                ("splits", [0, 4, 8, 16, 32]),
                ("valid_indices", [False, True]),
            ],
        ),
        (
            check_split_optional_statistics,
            [
                ("heads", [64, 128]),
                ("mode", ["raw", "norm"]),
                ("splits", [2, 3, 4, 8, 16, 32]),
                ("valid_indices", [False, True]),
            ],
        ),
        (
            check_norm_subnormal_products,
            [
                (
                    "api,heads,tokens,splits,capacity",
                    [
                        ("two_source", 16, 1, 1, 1024),
                        ("two_source", 16, 128, 1, 1024),
                        ("two_source", 16, 1, 4, 1024),
                        ("two_source", 16, 128, 4, 1024),
                        ("two_source", 64, 1, 1, 3),
                        ("two_source", 64, 128, 1, 1024),
                        ("two_source", 64, 4096, 1, 1024),
                        ("two_source", 64, 1, 4, 1024),
                        ("two_source", 128, 1, 1, 3),
                        ("two_source", 128, 128, 1, 1024),
                        ("two_source", 128, 4096, 1, 1024),
                        ("two_source", 128, 1, 4, 1024),
                        ("bf16", 64, 1, 1, 3),
                        ("bf16", 128, 1, 1, 3),
                    ],
                )
            ],
        ),
        (
            check_csr_capacity_limit,
            [("api", ["bf16", "two_source"]), ("source", ["prefix", "extend"])],
        ),
        (
            check_invalid_metadata,
            [
                (
                    "bad",
                    [
                        "q_dtype",
                        "q_stride",
                        "q_alignment",
                        "pool_alignment",
                        "positions_dtype",
                        "csr_dtype",
                        "missing_extend",
                        "output_shape",
                        "scale",
                    ],
                )
            ],
        ),
        (check_zero_tokens, []),
        (check_nondefault_stream_and_buffers, []),
        (
            check_bf16_dense,
            [
                ("singleton", [False, True]),
                ("raw,q_norm", [(False, False), (True, False), (True, True)]),
                ("heads", [8, 16, 32, 64, 128]),
            ],
        ),
        (
            check_bf16_stream_replay,
            [("tokens", [0, 1024, 1025, 2048, 2049]), ("heads", [64, 128])],
        ),
        (
            check_bf16_contract,
            [("bad", ["dtype", "shape", "strides", "indices", "empty_cache"])],
        ),
        (
            check_bf16_buffer_overlap,
            [
                (
                    "output,other",
                    list(itertools.product(bf16_outputs, bf16_inputs))
                    + list(itertools.combinations(bf16_outputs, 2)),
                ),
                ("offset", [0, 16]),
            ],
        ),
        (check_bf16_nonoverlapping_views, []),
        (
            check_norm_contract,
            [
                (
                    "bad",
                    ["rotated", "zero", "negative", "nan", "infinity", "underflow"],
                ),
                ("direct", [False, True]),
            ],
        ),
        (check_norm_zero_q, [("tokens", [0, 3])]),
        (check_norm_recomputed_on_graph_replay, []),
        (
            check_small_head_causal_prefill,
            [("splits", [1, 3]), ("mode", ["raw", "norm"]), ("heads", [16, 32])],
        ),
        (
            check_small_head_split_storage,
            [
                ("splits", [1, 2, 3, 4, 5, 7, 32]),
                ("mode", ["raw", "rotated", "norm"]),
                ("heads", [16, 32]),
            ],
        ),
        (
            check_two_source_dense,
            [
                ("valid_indices", [False, True]),
                ("with_sink", [False, True]),
                ("wide", [False, True]),
                ("mode", ["raw", "rotated", "norm"]),
                ("layout", ["interleaved", "separate", "padded"]),
                ("heads", [16, 32, 64, 128]),
            ],
        ),
        (
            check_two_source_empty_and_bounds,
            [
                ("large_grid", [False, True]),
                ("empty", ["prefix", "extend", "both", "omitted", "tokens"]),
                ("heads", [16, 32, 64, 128]),
            ],
        ),
        (
            check_two_source_rescale,
            [("mixed_scales", [False, True]), ("heads", [16, 64, 128])],
        ),
        (
            check_two_source_graph_replay,
            [
                ("valid_indices", [False, True]),
                ("mode", ["raw", "norm"]),
                ("heads", [16, 32, 64, 128]),
            ],
        ),
        (
            check_two_source_contract,
            [
                (
                    "bad",
                    [
                        "prefix_dtype",
                        "scale_dtype",
                        "prefix_rows",
                        "extend_rows",
                        "prefix_indices",
                        "extend_indices",
                        "prefix_ptr",
                        "missing_scale",
                        "missing_ptr",
                        "channel_stride",
                        "row_stride",
                        "unaligned",
                        "out_alias",
                        "stat_alias",
                        "norm_eps",
                        "backend",
                    ],
                )
            ],
        ),
        (
            check_two_source_h64_causal_prefill,
            [
                ("mode", ["raw", "norm"]),
                (
                    "tokens,topk",
                    [
                        (512, 512),
                        (768, 512),
                        (769, 512),
                        (1024, 448),
                        (1024, 512),
                        (1024, 768),
                        (1024, 1024),
                    ],
                ),
            ],
        ),
        (
            check_two_source_h64_q_scale_groups,
            [
                ("extend", [False, True]),
                ("valid_indices", [False, True]),
                ("rotated", [False, True]),
            ],
        ),
        (
            check_two_source_rope_storage_offset,
            [("mode", ["raw", "rotated", "norm"]), ("heads", [16, 32, 64, 128])],
        ),
        (
            check_two_source_scale_output_storage_offset,
            [("offset", [1, 3]), ("mode", ["raw"]), ("heads", [16, 32, 64, 128])],
        ),
        (
            check_two_source_index_storage_offset,
            [
                ("valid_indices", [False, True]),
                ("offset", [1, 3]),
                ("mode", ["raw"]),
                ("heads", [16, 32, 64, 128]),
            ],
        ),
        (
            check_fp8_split_dense,
            [
                ("with_sink", [False, True]),
                ("valid_indices", [False, True]),
                ("splits", [2, 4, 7]),
                ("mode", ["raw", "rotated", "norm"]),
                ("layout", ["interleaved", "separate", "padded"]),
                ("heads", [16, 32, 64, 128]),
            ],
        ),
        (
            check_fp8_decode_ring_view,
            [
                ("sources", ["both", "prefix", "extend", "empty"]),
                ("splits", [1, 3, 4, 32]),
                ("heads", [64, 128]),
            ],
        ),
        (
            check_fp8_split_graph_replay,
            [("mode", ["raw", "norm"]), ("heads", [16, 32, 64, 128])],
        ),
        (
            check_fp8_auto_split,
            [("heads", [16, 32, 64, 128]), ("mode", ["raw", "norm"])],
        ),
        (
            check_fp8_split_contract,
            [
                (
                    "bad",
                    [
                        "count",
                        "fraction",
                        "workspace_shape",
                        "workspace_dtype",
                        "workspace_overlap",
                        "single_workspace",
                    ],
                )
            ],
        ),
        (
            check_fp8_split_auto_and_poisoned_workspace,
            [
                ("splits", [4, 32]),
                ("valid_indices", [False, True]),
                ("mode", ["raw", "norm"]),
                ("heads", [16, 32, 64, 128]),
            ],
        ),
        (
            check_fp8_split_large_grid_replay,
            [
                ("splits", [1, 2, 4]),
                ("layout", ["interleaved", "separate", "padded"]),
                ("valid_indices", [False, True]),
                ("mode", ["raw", "rotated", "norm"]),
                ("heads", [64, 128]),
            ],
        ),
        (
            check_shared_kv_wave_boundaries,
            [
                ("heads", [64, 128]),
                ("valid_indices", [False, True]),
                ("mode", ["raw"]),
                (
                    "tokens",
                    [
                        320,
                        321,
                        384,
                        385,
                        512,
                        513,
                        640,
                        641,
                        768,
                        769,
                        896,
                        897,
                        1024,
                        1025,
                        2048,
                        2049,
                        4096,
                        1536,
                        2047,
                        3072,
                        4095,
                        4097,
                        8192,
                    ],
                ),
            ],
        ),
        (
            check_h64_common_prefill_contract,
            [
                ("valid_indices", [False, True]),
                ("layout", ["interleaved", "separate", "padded"]),
                ("mode", ["raw", "rotated", "norm"]),
                ("tokens", [511, 512, 1024, 1025]),
            ],
        ),
        (
            check_mid_batch_attention_routes,
            [
                ("layout", ["interleaved", "separate", "padded"]),
                ("mode", ["raw", "rotated", "norm"]),
                ("heads", [64, 128]),
                (
                    "tokens",
                    [
                        31,
                        32,
                        33,
                        47,
                        48,
                        63,
                        64,
                        65,
                        95,
                        96,
                        97,
                        127,
                        128,
                        129,
                        255,
                        256,
                        257,
                        383,
                        384,
                        385,
                        768,
                        769,
                        1024,
                    ],
                ),
            ],
        ),
        (check_h64_unused_split_flags, []),
        (
            check_h64_split_pair_reduce,
            [
                ("layout", ["interleaved", "padded"]),
                ("mode", ["raw", "rotated", "norm"]),
                ("tokens", [48, 49, 64, 66, 96, 128, 200, 512]),
            ],
        ),
        (
            check_mid_batch_attention_capacity,
            [
                ("mode", ["raw"]),
                ("capacity", [511, 512, 513, 767, 768, 769, 1023, 1024, 1025]),
                (
                    "tokens,heads",
                    [
                        (32, 128),
                        (48, 128),
                        (64, 128),
                        (64, 64),
                        (96, 64),
                        (128, 64),
                        (256, 64),
                        (128, 128),
                        (256, 128),
                    ],
                ),
            ],
        ),
        (
            check_h64_large_prefill_capacity,
            [
                ("valid_indices", [False, True]),
                ("layout", ["interleaved", "separate", "padded"]),
                ("mode", ["raw", "rotated", "norm"]),
                ("capacity", [1023, 1024, 1025]),
                ("tokens", [2048, 4096, 8192, 16384]),
            ],
        ),
        (
            check_h128_normalized_decode,
            [
                ("layout", ["separate", "interleaved", "padded"]),
                ("tokens", [256, 512]),
            ],
        ),
        (
            check_h128_large_shared_kv_capacity,
            [
                ("valid_indices", [False, True]),
                ("layout", ["interleaved", "separate", "padded"]),
                ("mode", ["raw", "rotated", "norm"]),
                ("capacity", [1023, 1024, 1025]),
                ("tokens", [1025, 2048, 4096, 16384]),
            ],
        ),
        (
            check_native_split_integer_width_and_error_recovery,
            [("bad_splits", [4294967297, -4294967295])],
        ),
        (
            check_prefill_address_width,
            [
                (
                    "tokens,heads,topk",
                    [
                        (128, 64, 512),
                        (48, 128, 512),
                        (128, 128, 512),
                        (512, 64, 1024),
                        (2048, 64, 1024),
                        (256, 32, 1024),
                        (256, 32, 512),
                    ],
                ),
                ("rows", [3, 5]),
                ("wide_view", ["unified_kv", "unified_kv_scale", "kv", "kv_scale"]),
            ],
        ),
        (
            check_q_16byte_storage_offset,
            [
                ("q_norm", [False, True]),
                ("heads", [64, 128]),
                ("api", ["bf16", "two_source"]),
            ],
        ),
        (
            check_softmax_scale_base2_range_and_error_recovery,
            [("direct", [False, True]), ("api", ["bf16", "two_source"])],
        ),
        (check_public_api_has_no_debug_output, [("api", ["bf16", "two_source"])]),
    ]
    rows = []
    for fn, axes in checks:
        passed = 0
        for values in itertools.product(*(values for _, values in axes)):
            kwargs = {}
            for (names, _), value in zip(axes, values):
                names = names.split(",")
                values_for_axis = (value,) if len(names) == 1 else value
                kwargs.update(zip(names, values_for_axis))
            try:
                fn(**kwargs)
            except Exception as error:
                raise AssertionError(f"{fn.__name__} failed with {kwargs}") from error
            passed += 1
        rows.append({"check": fn.__name__, "passed": passed})
        aiter.logger.info("%s: %d cases passed", fn.__name__, passed)
    aiter.logger.info(
        "fused_norm_rope_attn_rope_cast correctness (%d cases, markdown):\n%s",
        sum(row["passed"] for row in rows),
        pd.DataFrame(rows).to_markdown(index=False),
    )
    return rows


def main():
    if (
        not torch.cuda.is_available()
        or get_gfx_runtime_for_device() not in SUPPORTED_GFX
    ):
        aiter.logger.warning("fused_norm_rope_attn_rope_cast requires gfx950; skipping")
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="Fused v4.1 correctness/performance sweep; torch is reference only.",
    )
    parser.add_argument(
        "-d",
        "--dtype",
        type=dtypes.str2Dtype,
        choices=[dtypes.bf16],
        nargs="+",
        default=[dtypes.bf16],
    )
    parser.add_argument(
        "-b",
        "--batch",
        type=int,
        nargs="+",
        default=[1, 128, 1024],
        help="Query count T (independent requests in decode)",
    )
    parser.add_argument(
        "-H",
        "--heads",
        type=int,
        choices=[16, 32, 64, 128],
        nargs="+",
        default=[16, 32, 64, 128],
    )
    parser.add_argument(
        "--topk",
        type=int,
        nargs="+",
        default=[512, 1024, 2048],
        help="Selected prefix rows per query, excluding the old prefill SWA tail",
    )
    parser.add_argument(
        "--window",
        type=int,
        nargs="+",
        default=[128],
        help="Causal prefill window / per-request decode history",
    )
    parser.add_argument("--pool-rows", type=int, nargs="+", default=[65536])
    parser.add_argument(
        "--modes",
        choices=["unprepared", "rotated", "norm"],
        nargs="+",
        default=["unprepared"],
    )
    parser.add_argument(
        "--stages",
        choices=["decode", "prefill"],
        nargs="+",
        default=["decode", "prefill"],
    )
    parser.add_argument(
        "-l",
        "--layout",
        choices=["interleaved", "separate"],
        nargs="+",
        default=["interleaved"],
    )
    parser.add_argument(
        "--splits",
        type=int,
        choices=range(33),
        nargs="+",
        default=[0],
        help="0: public API auto selection; 1..32: explicit split count",
    )
    options = parser.parse_args()
    if (
        min(options.batch + options.topk + options.pool_rows) <= 0
        or min(options.window) < 0
    ):
        parser.error(
            "batch, topk and pool-rows must be positive; window must be nonnegative"
        )
    if max(options.topk) > min(options.pool_rows):
        parser.error("topk must not exceed pool-rows")
    if "prefill" in options.stages and max(options.topk) + max(options.window) > min(
        options.pool_rows
    ):
        parser.error("prefill topk + window must not exceed pool-rows")
    torch.backends.cuda.matmul.allow_tf32 = False
    run_contract_checks()
    rows = []
    for (
        batch,
        heads,
        topk,
        window,
        pool_rows,
        dtype,
        mode,
        stage,
        layout,
        splits,
    ) in itertools.product(
        options.batch,
        options.heads,
        options.topk,
        options.window,
        options.pool_rows,
        options.dtype,
        options.modes,
        options.stages,
        options.layout,
        options.splits,
    ):
        rows.append(
            test_fused_norm_rope_attn_rope_cast(
                batch,
                heads,
                topk,
                window,
                pool_rows,
                dtype,
                mode,
                stage,
                layout,
                splits,
            )
        )
    df = pd.DataFrame(rows)
    aiter.logger.info(
        "TFLOPS: effective QK+PV; TB/s: logical I/O, excluding scratch/cache effects."
    )
    aiter.logger.info(
        "fused_norm_rope_attn_rope_cast summary (markdown):\n%s",
        df.to_markdown(index=False),
    )


if __name__ == "__main__":
    main()
