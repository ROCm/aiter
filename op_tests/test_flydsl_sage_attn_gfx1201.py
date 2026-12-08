# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1201 FlyDSL Sage attention (INT8 Q K^T, FP8 P V) against the Triton fav3_sage
kernel on the same quantized inputs and against an fp32 reference."""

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
from aiter.ops.triton.utils._triton import arch_info

if arch_info.get_arch() != "gfx1201":
    pytest.skip(
        "the FlyDSL Sage attention kernel is gfx1201 only", allow_module_level=True
    )

from aiter.ops.flydsl.sage_attn_gfx1201 import (  # noqa: E402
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


def _triton_kernel(q8, k8, v8, qs, ks, vs, causal, layout):
    """The Triton fav3_sage kernel on the quantized inputs, with the route off."""
    cfg = get_sage_fwd_configs(block_m=BLOCK_M, block_n=BLOCK_N)
    saved = os.environ.get(_ROUTE_ENV)
    os.environ[_ROUTE_ENV] = "0"
    try:
        out = fav3_sage_func(
            q8, k8, v8, qs, ks, vs, causal=causal, layout=layout, config=cfg
        )
    finally:
        if saved is None:
            os.environ.pop(_ROUTE_ENV, None)
        else:
            os.environ[_ROUTE_ENV] = saved
    return out[0] if isinstance(out, tuple) else out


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


def test_bshd_v_path_matches_transposed():
    q, k, v = _inputs(1, 1024, 1024, 4, 4, 128, "bshd")
    q8, qs, k8, ks, v8, vs = sage_quant(
        q, k, v, FP8, torch.finfo(FP8).max, BLKQ=BLOCK_M, BLKK=BLOCK_N, layout="bshd"
    )
    common = dict(block_m=BLOCK_M, block_n=BLOCK_N)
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
    ],
)
def test_rejects_bad_inputs(which, mutate, message):
    q, k, v = _inputs(1, 256, 256, 4, 4, 128, "bshd")
    q8, qs, k8, ks, v8, vs = sage_quant(
        q, k, v, FP8, torch.finfo(FP8).max, BLKQ=BLOCK_M, BLKK=BLOCK_N, layout="bshd"
    )
    tensors = {"q": q8, "k": k8, "v": sage_v_transposed(v8, BLOCK_N)}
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
        )
