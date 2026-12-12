# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1201 FlyDSL Sage attention (INT8 Q K^T, FP8 P V) against the Triton fav3_sage
kernel on the same quantized inputs and against an fp32 reference."""

import math
import os

import pytest
import torch
import torch.nn.functional as F

import aiter
from aiter.ops.triton.attention.fav3_sage import (
    fav3_sage_func,
    fav3_sage_wrapper_func,
    get_sage_fwd_configs,
)
from aiter.ops.triton.quant.sage_attention_quant_wrappers import sage_quant
from aiter.ops.triton.quant.sage_quant_gfx1201 import sage_quant_gfx1201
from aiter.ops.triton.utils._triton import arch_info

if arch_info.get_arch() != "gfx1201":
    pytest.skip(
        "the FlyDSL Sage attention kernel is gfx1201 only", allow_module_level=True
    )

from aiter.ops.flydsl.sage_attn_gfx1201 import (
    flydsl_sage_attn_gfx1201,
    sage_v_transposed,
)

FP8 = aiter.dtypes.fp8
BLOCK_M, BLOCK_N = 256, 32
_ROUTE_ENV = "AITER_SAGE_GFX1201_FLYDSL"


def _cos(a, b):
    return float(F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0))


def _inputs(batch, seq_q, seq_k, heads, kv_heads, head_dim, layout, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def rand(seq, h):
        shape = (
            (batch, seq, h, head_dim) if layout == "bshd" else (batch, h, seq, head_dim)
        )
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=g)

    return rand(seq_q, heads), rand(seq_k, kv_heads), rand(seq_k, kv_heads)


def _reference(q, k, v, causal, layout):
    if layout == "bshd":
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    group = q.shape[1] // k.shape[1]
    if group > 1:
        k = k.repeat_interleave(group, dim=1)
        v = v.repeat_interleave(group, dim=1)
    out = F.scaled_dot_product_attention(
        q.float(), k.float(), v.float(), is_causal=causal
    )
    return out.transpose(1, 2) if layout == "bshd" else out


def _triton_kernel(q8, k8, v8, qs, ks, vs, causal, layout, return_lse=False):
    """The Triton fav3_sage kernel on the quantized inputs, with the route off."""
    cfg = get_sage_fwd_configs(block_m=BLOCK_M, block_n=BLOCK_N)
    saved = os.environ.get(_ROUTE_ENV)
    os.environ[_ROUTE_ENV] = "0"
    try:
        out, lse = fav3_sage_func(
            q8,
            k8,
            v8,
            qs,
            ks,
            vs,
            causal=causal,
            return_lse=return_lse,
            layout=layout,
            config=cfg,
        )
    finally:
        if saved is None:
            os.environ.pop(_ROUTE_ENV, None)
        else:
            os.environ[_ROUTE_ENV] = saved
    return (out, lse) if return_lse else out


def _reference_lse(q8, qs, k8, ks, causal, layout):
    """Exact log-sum-exp (natural log) of the dequantized scores the kernels see:
    Q carries softmax_scale * log2 e, so the scores are in log2 units."""
    if layout == "bshd":
        q8, k8 = q8.transpose(1, 2), k8.transpose(1, 2)
    group = q8.shape[1] // k8.shape[1]
    if group > 1:
        k8 = k8.repeat_interleave(group, dim=1)
        ks = ks.repeat_interleave(group, dim=1)
    q = q8.float() * qs.repeat_interleave(BLOCK_M, dim=-1)[..., : q8.shape[2], None]
    k = k8.float() * ks.repeat_interleave(BLOCK_N, dim=-1)[..., : k8.shape[2], None]
    scores = (q @ k.transpose(-1, -2)) * math.log(2.0)
    if causal:
        mask = torch.ones(scores.shape[-2:], dtype=torch.bool, device=q.device).tril()
        scores = scores.masked_fill(~mask, float("-inf"))
    return torch.logsumexp(scores, dim=-1)


CASES = [
    # (batch, seq_q, seq_k, heads, kv_heads, head_dim, causal, layout, out_dtype)
    pytest.param(2, 4096, 4096, 8, 8, 128, False, "bshd", torch.bfloat16, id="dense"),
    pytest.param(
        1, 16452, 16452, 4, 4, 128, False, "bshd", torch.bfloat16, id="tail-16452"
    ),
    pytest.param(
        2, 1000, 1000, 4, 4, 128, False, "bshd", torch.bfloat16, id="tail-1000"
    ),
    pytest.param(
        1, 777, 777, 4, 4, 128, False, "bshd", torch.float16, id="tail-777-f16"
    ),
    pytest.param(1, 4096, 4096, 8, 8, 128, True, "bshd", torch.bfloat16, id="causal"),
    pytest.param(
        1, 4117, 4117, 4, 4, 128, True, "bshd", torch.bfloat16, id="causal-tail"
    ),
    pytest.param(
        1, 4096, 4096, 32, 8, 128, True, "bshd", torch.bfloat16, id="gqa-32-8"
    ),
    pytest.param(1, 2048, 2048, 8, 1, 128, False, "bshd", torch.bfloat16, id="mqa"),
    pytest.param(2, 2048, 2048, 8, 8, 128, False, "bhsd", torch.bfloat16, id="bhsd"),
    pytest.param(
        2, 200, 333, 8, 8, 128, False, "bshd", torch.bfloat16, id="cross-200-333"
    ),
    pytest.param(
        2, 4096, 77, 8, 8, 128, False, "bshd", torch.bfloat16, id="cross-4096-77"
    ),
    pytest.param(
        1, 2048, 2048, 8, 8, 64, False, "bshd", torch.bfloat16, id="head-dim-64"
    ),
]


@pytest.mark.parametrize(
    "batch, seq_q, seq_k, heads, kv_heads, head_dim, causal, layout, out_dtype", CASES
)
def test_matches_triton_kernel_and_reference(
    batch, seq_q, seq_k, heads, kv_heads, head_dim, causal, layout, out_dtype
):
    q, k, v = _inputs(batch, seq_q, seq_k, heads, kv_heads, head_dim, layout)
    ref = _reference(q, k, v, causal, layout)
    q8, qs, k8, ks, v8, vs = sage_quant(
        q, k, v, FP8, torch.finfo(FP8).max, BLKQ=BLOCK_M, BLKK=BLOCK_N, layout=layout
    )
    out = flydsl_sage_attn_gfx1201(
        q8,
        qs,
        k8,
        ks,
        sage_v_transposed(v8, BLOCK_N, layout),
        vs,
        causal=causal,
        block_m=BLOCK_M,
        block_n=BLOCK_N,
        v_transposed=True,
        layout=layout,
        out_dtype=out_dtype,
    )
    torch.cuda.synchronize()
    assert out.dtype == out_dtype and out.shape == q.shape
    assert not torch.isnan(out).any()
    tri = _triton_kernel(q8, k8, v8, qs, ks, vs, causal, layout)
    # Same quantized inputs, same scheme: the two kernels agree to fp8 / fp32
    # ordering noise; both sit at the Sage accuracy band against fp32 attention.
    assert _cos(out, tri) >= 0.9999
    assert _cos(out, ref) >= _cos(tri, ref) - 2e-4
    assert _cos(out, ref) >= 0.999


@pytest.mark.parametrize(
    "batch, seq_q, seq_k, heads, kv_heads, head_dim, causal, layout",
    [
        pytest.param(2, 4096, 4096, 8, 8, 128, False, "bshd", id="dense"),
        pytest.param(2, 1000, 1000, 4, 4, 128, False, "bshd", id="tail-1000"),
        pytest.param(1, 4117, 4117, 4, 4, 128, True, "bshd", id="causal-tail"),
        pytest.param(1, 2048, 2048, 32, 8, 128, False, "bshd", id="gqa-32-8"),
        pytest.param(2, 2048, 2048, 8, 8, 128, False, "bhsd", id="bhsd"),
        pytest.param(2, 200, 333, 8, 8, 128, False, "bshd", id="cross-200-333"),
    ],
)
def test_return_lse(batch, seq_q, seq_k, heads, kv_heads, head_dim, causal, layout):
    """The LSE output equals the Triton kernel's and the exact log-sum-exp of the
    dequantized scores; the attention output does not change with it."""
    q, k, v = _inputs(batch, seq_q, seq_k, heads, kv_heads, head_dim, layout)
    q8, qs, k8, ks, v8, vs = sage_quant(
        q, k, v, FP8, torch.finfo(FP8).max, BLKQ=BLOCK_M, BLKK=BLOCK_N, layout=layout
    )
    common = {
        "causal": causal,
        "block_m": BLOCK_M,
        "block_n": BLOCK_N,
        "v_transposed": True,
        "layout": layout,
    }
    v_t = sage_v_transposed(v8, BLOCK_N, layout)
    out_plain = flydsl_sage_attn_gfx1201(q8, qs, k8, ks, v_t, vs, **common)
    out, lse = flydsl_sage_attn_gfx1201(
        q8, qs, k8, ks, v_t, vs, return_lse=True, **common
    )
    torch.cuda.synchronize()
    assert lse.shape == (batch, heads, seq_q) and lse.dtype == torch.float32
    torch.testing.assert_close(out, out_plain, atol=0, rtol=0)
    _, tri_lse = _triton_kernel(q8, k8, v8, qs, ks, vs, causal, layout, True)
    ref_lse = _reference_lse(q8, qs, k8, ks, causal, layout)
    # l sums the fp8-rounded probabilities, the ones P V consumes, so out and
    # lse stay consistent (a ring merge of two shards reproduces the one-pass
    # result); the LSE therefore carries the fp8 rounding of P: 6e-3 on these
    # random inputs, 1.6e-2 on the short causal rows, against the exact
    # log-sum-exp (the Triton kernel sums P in fp32 and matches it).
    torch.testing.assert_close(lse, ref_lse, atol=5e-2, rtol=0)
    torch.testing.assert_close(lse, tri_lse, atol=5e-2, rtol=0)


def test_route_return_lse_from_fav3_sage_wrapper():
    """With return_lse the public wrapper still runs the FlyDSL kernel and returns
    the LSE of the un-smoothed scores, like the Triton path."""
    q, k, v = _inputs(1, 1000, 1000, 8, 4, 128, "bshd", seed=2)
    out, lse = fav3_sage_wrapper_func(q, k, v, causal=False, return_lse=True)
    out_plain = fav3_sage_wrapper_func(q, k, v, causal=False, return_lse=False)
    torch.testing.assert_close(out, out_plain, atol=0, rtol=0)
    saved = os.environ.get(_ROUTE_ENV)
    os.environ[_ROUTE_ENV] = "0"
    try:
        tri_out, tri_lse = fav3_sage_wrapper_func(
            q, k, v, causal=False, return_lse=True
        )
    finally:
        if saved is None:
            os.environ.pop(_ROUTE_ENV, None)
        else:
            os.environ[_ROUTE_ENV] = saved
    qb, kb = q.transpose(1, 2).float(), k.transpose(1, 2).float()
    kb = kb.repeat_interleave(qb.shape[1] // kb.shape[1], dim=1)
    ref_lse = torch.logsumexp(qb @ kb.transpose(-1, -2) * 128**-0.5, dim=-1)
    assert lse.shape == ref_lse.shape
    # The two paths quantize slightly differently (fp32 against bf16 K mean)
    # and the FlyDSL l carries the fp8 rounding of P (see test_return_lse);
    # 6e-3 here against the exact log-sum-exp of the unquantized scores.
    assert _cos(out, tri_out) >= 0.9995
    torch.testing.assert_close(lse, tri_lse, atol=5e-2, rtol=0)
    torch.testing.assert_close(lse, ref_lse, atol=5e-2, rtol=0)


def _bits(t):
    return t.view(torch.int8) if t.dtype == FP8 else t


def test_quantization_and_path_are_deterministic():
    """Two runs give bit-identical results: the K smoothing mean is a fixed-order
    sum (per-block partial sums added in block order), the V scale an order-free
    max, and the kernel has no atomics."""
    q, k, v = _inputs(1, 4117, 4117, 8, 8, 128, "bshd", seed=3)
    runs = [
        sage_quant_gfx1201(q, k, v, BLKQ=BLOCK_M, BLKK=BLOCK_N, return_lse=True)
        for _ in range(2)
    ]
    for a, b in zip(*runs):
        assert torch.equal(_bits(a), _bits(b))
    outs = [
        fav3_sage_wrapper_func(q, k, v, causal=False, return_lse=True) for _ in range(2)
    ]
    assert torch.equal(outs[0][0], outs[1][0]) and torch.equal(outs[0][1], outs[1][1])


def test_bshd_v_path_matches_transposed():
    q, k, v = _inputs(1, 1024, 1024, 4, 4, 128, "bshd")
    q8, qs, k8, ks, v8, vs = sage_quant(
        q, k, v, FP8, torch.finfo(FP8).max, BLKQ=BLOCK_M, BLKK=BLOCK_N, layout="bshd"
    )
    common = {"block_m": BLOCK_M, "block_n": BLOCK_N}
    a = flydsl_sage_attn_gfx1201(q8, qs, k8, ks, v8, vs, **common)
    b = flydsl_sage_attn_gfx1201(
        q8, qs, k8, ks, sage_v_transposed(v8, BLOCK_N), vs, v_transposed=True, **common
    )
    torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_row_groups_agree():
    q, k, v = _inputs(1, 1024, 1024, 4, 4, 128, "bshd")
    q8, qs, k8, ks, v8, vs = sage_quant(
        q, k, v, FP8, torch.finfo(FP8).max, BLKQ=BLOCK_M, BLKK=BLOCK_N, layout="bshd"
    )
    v_t = sage_v_transposed(v8, BLOCK_N)
    outs = [
        flydsl_sage_attn_gfx1201(
            q8,
            qs,
            k8,
            ks,
            v_t,
            vs,
            block_m=BLOCK_M,
            block_n=BLOCK_N,
            v_transposed=True,
            row_groups=rg,
        )
        for rg in (1, 2)
    ]
    torch.testing.assert_close(outs[0], outs[1], atol=0, rtol=0)


def test_route_from_fav3_sage_wrapper():
    """The public wrapper runs the FlyDSL kernel on gfx1201 and the Triton kernel with the env off."""
    q, k, v = _inputs(1, 1000, 1000, 8, 8, 128, "bshd", seed=1)
    ref = _reference(q, k, v, False, "bshd")
    out = fav3_sage_wrapper_func(q, k, v, causal=False, return_lse=False, layout="bshd")
    out = out[0] if isinstance(out, tuple) else out
    saved = os.environ.get(_ROUTE_ENV)
    os.environ[_ROUTE_ENV] = "0"
    try:
        tri = fav3_sage_wrapper_func(
            q, k, v, causal=False, return_lse=False, layout="bshd"
        )
    finally:
        if saved is None:
            os.environ.pop(_ROUTE_ENV, None)
        else:
            os.environ[_ROUTE_ENV] = saved
    tri = tri[0] if isinstance(tri, tuple) else tri
    # The gfx1201 path quantizes with sage_quant_gfx1201 (K mean subtracted in
    # fp32, sage_quant subtracts it in bf16), so the two outputs differ in the
    # quantization, not in the kernel; both sit in the Sage band.
    assert _cos(out, tri) >= 0.9995
    assert _cos(out, ref) >= 0.999 and _cos(out, ref) >= _cos(tri, ref) - 2e-4


@pytest.mark.parametrize(
    "which, mutate, message",
    [
        ("q", lambda t: t.float(), "must be int8"),
        ("v", lambda t: t.view(torch.int8), "must be fp8 e4m3"),
        ("v", lambda t: t[..., :-1].contiguous(), "padded"),
        ("k", lambda t: t[:, :, :3].contiguous(), "head count dividing"),
        ("q", lambda t: t.transpose(1, 2).contiguous().transpose(1, 2), "contiguous"),
        ("lse", lambda t: t[:, :, :-1], "lse must be"),
    ],
)
def test_rejects_bad_inputs(which, mutate, message):
    q, k, v = _inputs(1, 256, 256, 4, 4, 128, "bshd")
    q8, qs, k8, ks, v8, vs = sage_quant(
        q, k, v, FP8, torch.finfo(FP8).max, BLKQ=BLOCK_M, BLKK=BLOCK_N, layout="bshd"
    )
    tensors = {
        "q": q8,
        "k": k8,
        "v": sage_v_transposed(v8, BLOCK_N),
        "lse": torch.empty((1, 4, 256), dtype=torch.float32, device="cuda"),
    }
    tensors[which] = mutate(tensors[which])
    with pytest.raises(ValueError, match=message):
        flydsl_sage_attn_gfx1201(
            tensors["q"],
            qs,
            tensors["k"],
            ks,
            tensors["v"],
            vs,
            block_m=BLOCK_M,
            block_n=BLOCK_N,
            v_transposed=True,
            return_lse=which == "lse",
            lse=tensors["lse"] if which == "lse" else None,
        )
