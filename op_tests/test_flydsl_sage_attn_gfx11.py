# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx11 FlyDSL Sage attention (INT8 Q K^T, 16-bit P V) against the Triton fav3_sage
kernel on the same quantized inputs and against an fp32 reference."""

import math
import os

import pytest
import torch
import torch.nn.functional as F

from aiter.ops.triton.attention.fav3_sage import (
    _GFX11_FLYDSL_ARCHS,
    _gfx11_kernel_options,
    fav3_sage_func,
    fav3_sage_wrapper_func,
    get_sage_fwd_configs,
)
from aiter.ops.triton.quant.sage_attention_quant_wrappers import sage_quant
from aiter.ops.triton.utils._triton import arch_info

if arch_info.get_arch() not in _GFX11_FLYDSL_ARCHS:
    pytest.skip(
        "the gfx11 FlyDSL Sage attention kernel is routed on "
        f"{', '.join(_GFX11_FLYDSL_ARCHS)} only",
        allow_module_level=True,
    )

from aiter.ops.flydsl.sage_attn_gfx11 import flydsl_sage_attn_gfx11
from aiter.ops.triton.quant.sage_quant_gfx11 import (
    sage_quant_gfx11,
    sage_v_transposed_gfx11,
)

BLOCK_M, BLOCK_N = 128, 64
_ROUTE_ENV = "AITER_SAGE_GFX11_FLYDSL"


def _cos(a, b):
    return float(F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0))


def _inputs(batch, seq_q, seq_k, heads, kv_heads, head_dim, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def rand(seq, h):
        return torch.randn(
            (batch, seq, h, head_dim), device="cuda", dtype=torch.float16, generator=g
        )

    return rand(seq_q, heads), rand(seq_k, kv_heads), rand(seq_k, kv_heads)


def _reference(q, k, v, causal):
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    group = q.shape[1] // k.shape[1]
    if group > 1:
        k = k.repeat_interleave(group, dim=1)
        v = v.repeat_interleave(group, dim=1)
    out = F.scaled_dot_product_attention(
        q.float(), k.float(), v.float(), is_causal=causal
    )
    return out.transpose(1, 2)


def _quant(q, k, v):
    """sage_quant as the Triton path uses it on gfx11: int8 Q / K, V passed through at 16 bits."""
    return sage_quant(
        q, k, v, torch.float16, None, BLKQ=BLOCK_M, BLKK=BLOCK_N, layout="bshd"
    )


def _with_route_off(fn):
    saved = os.environ.get(_ROUTE_ENV)
    os.environ[_ROUTE_ENV] = "0"
    try:
        return fn()
    finally:
        if saved is None:
            os.environ.pop(_ROUTE_ENV, None)
        else:
            os.environ[_ROUTE_ENV] = saved


def _triton_kernel(q8, k8, v16, qs, ks, vs, causal, return_lse=False):
    """The Triton fav3_sage kernel on the quantized inputs, with the route off."""
    cfg = get_sage_fwd_configs(block_m=BLOCK_M, block_n=BLOCK_N)
    out, lse = _with_route_off(
        lambda: fav3_sage_func(
            q8,
            k8,
            v16,
            qs,
            ks,
            vs,
            causal=causal,
            return_lse=return_lse,
            layout="bshd",
            config=cfg,
        )
    )
    return (out, lse) if return_lse else out


def _reference_lse(q8, qs, k8, ks, causal):
    """Exact log-sum-exp (natural log) of the dequantized scores the kernels see:
    Q carries softmax_scale * log2 e, so the scores are in log2 units."""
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
    # (batch, seq_q, seq_k, heads, kv_heads, head_dim, causal)
    pytest.param(1, 4096, 4096, 8, 8, 128, False, id="dense"),
    pytest.param(1, 4160, 4160, 4, 4, 128, False, id="tail-4160"),
    pytest.param(2, 1000, 1000, 4, 4, 128, False, id="tail-1000"),
    pytest.param(1, 777, 777, 4, 4, 128, False, id="tail-777"),
    pytest.param(1, 2048, 2048, 8, 8, 128, True, id="causal"),
    pytest.param(1, 2117, 2117, 4, 4, 128, True, id="causal-tail"),
    pytest.param(1, 2048, 2048, 32, 8, 128, True, id="gqa-32-8"),
    pytest.param(1, 2048, 2048, 8, 1, 128, False, id="mqa"),
    pytest.param(2, 200, 333, 8, 8, 128, False, id="cross-200-333"),
    pytest.param(2, 2048, 77, 8, 8, 128, False, id="cross-2048-77"),
    pytest.param(1, 2048, 2048, 8, 8, 64, False, id="head-dim-64"),
]


@pytest.mark.parametrize(
    "batch, seq_q, seq_k, heads, kv_heads, head_dim, causal", CASES
)
def test_matches_triton_kernel_and_reference(
    batch, seq_q, seq_k, heads, kv_heads, head_dim, causal
):
    q, k, v = _inputs(batch, seq_q, seq_k, heads, kv_heads, head_dim)
    ref = _reference(q, k, v, causal)
    q8, qs, k8, ks, v16, vs = _quant(q, k, v)
    out = flydsl_sage_attn_gfx11(
        q8,
        qs,
        k8,
        ks,
        sage_v_transposed_gfx11(v16, BLOCK_N),
        causal=causal,
        block_m=BLOCK_M,
        block_n=BLOCK_N,
        v_transposed=True,
    )
    torch.cuda.synchronize()
    assert out.dtype == torch.float16 and out.shape == q.shape
    assert not torch.isnan(out).any()
    tri = _triton_kernel(q8, k8, v16, qs, ks, vs, causal)
    # Same quantized inputs, same scheme: the two kernels agree to f16 / fp32
    # ordering noise; both sit at the Sage accuracy band against fp32 attention.
    assert _cos(out, tri) >= 0.9999
    assert _cos(out, ref) >= _cos(tri, ref) - 2e-4
    assert _cos(out, ref) >= 0.999


@pytest.mark.parametrize(
    "batch, seq_q, seq_k, heads, kv_heads, head_dim, causal",
    [
        pytest.param(1, 4096, 4096, 8, 8, 128, False, id="dense"),
        pytest.param(2, 1000, 1000, 4, 4, 128, False, id="tail-1000"),
        pytest.param(1, 2117, 2117, 4, 4, 128, True, id="causal-tail"),
        pytest.param(1, 2048, 2048, 32, 8, 128, False, id="gqa-32-8"),
        pytest.param(2, 200, 333, 8, 8, 128, False, id="cross-200-333"),
    ],
)
def test_return_lse(batch, seq_q, seq_k, heads, kv_heads, head_dim, causal):
    """The LSE output equals the Triton kernel's and the exact log-sum-exp of the
    dequantized scores; the attention output does not change with it."""
    q, k, v = _inputs(batch, seq_q, seq_k, heads, kv_heads, head_dim)
    q8, qs, k8, ks, v16, vs = _quant(q, k, v)
    common = {
        "causal": causal,
        "block_m": BLOCK_M,
        "block_n": BLOCK_N,
        "v_transposed": True,
    }
    v_t = sage_v_transposed_gfx11(v16, BLOCK_N)
    out_plain = flydsl_sage_attn_gfx11(q8, qs, k8, ks, v_t, **common)
    out, lse = flydsl_sage_attn_gfx11(q8, qs, k8, ks, v_t, return_lse=True, **common)
    torch.cuda.synchronize()
    assert lse.shape == (batch, heads, seq_q) and lse.dtype == torch.float32
    torch.testing.assert_close(out, out_plain, atol=0, rtol=0)
    _, tri_lse = _triton_kernel(q8, k8, v16, qs, ks, vs, causal, True)
    ref_lse = _reference_lse(q8, qs, k8, ks, causal)
    # l sums P in fp32; the kernels differ from the exact value by fp32 ordering.
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=0)
    torch.testing.assert_close(lse, tri_lse, atol=1e-3, rtol=0)


def test_bf16_v_and_output():
    """A bf16 V (the other 16-bit type the wrapper's v_dtype allows) through the
    kernel against the Triton kernel on the same inputs."""
    g = torch.Generator(device="cuda").manual_seed(5)
    q, k, v = (
        torch.randn((1, 1024, 4, 128), device="cuda", dtype=torch.bfloat16, generator=g)
        for _ in range(3)
    )
    q8, qs, k8, ks, v16, vs = sage_quant(
        q, k, v, torch.bfloat16, None, BLKQ=BLOCK_M, BLKK=BLOCK_N, layout="bshd"
    )
    out = flydsl_sage_attn_gfx11(
        q8,
        qs,
        k8,
        ks,
        sage_v_transposed_gfx11(v16, BLOCK_N),
        block_m=BLOCK_M,
        block_n=BLOCK_N,
        v_transposed=True,
    )
    assert out.dtype == torch.bfloat16
    tri = _triton_kernel(q8, k8, v16, qs, ks, vs, False)
    assert _cos(out, tri) >= 0.9999
    assert _cos(out, _reference(q, k, v, False)) >= 0.999


def test_output_dtype_bf16():
    """A bf16 output from an f16 V (what the fav3_sage routes return)."""
    q, k, v = _inputs(1, 1024, 1024, 4, 4, 128)
    q8, qs, k8, ks, v16, _vs = _quant(q, k, v)
    v_t = sage_v_transposed_gfx11(v16, BLOCK_N)
    common = {"block_m": BLOCK_M, "block_n": BLOCK_N, "v_transposed": True}
    out16 = flydsl_sage_attn_gfx11(q8, qs, k8, ks, v_t, **common)
    out_bf = flydsl_sage_attn_gfx11(
        q8, qs, k8, ks, v_t, out_dtype=torch.bfloat16, **common
    )
    assert out_bf.dtype == torch.bfloat16
    torch.testing.assert_close(out_bf.float(), out16.float(), atol=2e-2, rtol=1e-2)


def test_bshd_v_path_matches_transposed():
    q, k, v = _inputs(1, 1024, 1024, 4, 4, 128)
    q8, qs, k8, ks, v16, _vs = _quant(q, k, v)
    common = {"block_m": BLOCK_M, "block_n": BLOCK_N}
    a = flydsl_sage_attn_gfx11(q8, qs, k8, ks, v16, **common)
    b = flydsl_sage_attn_gfx11(
        q8,
        qs,
        k8,
        ks,
        sage_v_transposed_gfx11(v16, BLOCK_N),
        v_transposed=True,
        **common,
    )
    torch.testing.assert_close(a, b, atol=0, rtol=0)


@pytest.mark.parametrize("causal", [False, True])
def test_waves_independent_of_q_block(causal):
    """A workgroup may span several Q scale blocks (16 waves over the 128-row
    blocks, the gfx1151 option at head dim 64) or a part of one; the output is
    identical, the kernel reads one Q scale per wave."""
    q, k, v = _inputs(1, 2117, 2117, 4, 4, 64, seed=3)
    q8, qs, k8, ks, v16, _vs = _quant(q, k, v)
    v_t = sage_v_transposed_gfx11(v16, BLOCK_N)
    common = {"causal": causal, "block_m": BLOCK_M, "block_n": BLOCK_N}
    base = flydsl_sage_attn_gfx11(q8, qs, k8, ks, v_t, v_transposed=True, **common)
    for num_waves in (16, 4):
        out = flydsl_sage_attn_gfx11(
            q8, qs, k8, ks, v_t, v_transposed=True, num_waves=num_waves, **common
        )
        torch.testing.assert_close(out, base, atol=0, rtol=0)
    with pytest.raises(ValueError, match="num_waves"):
        flydsl_sage_attn_gfx11(
            q8, qs, k8, ks, v_t, v_transposed=True, num_waves=6, **common
        )


def test_route_option_wide_heads():
    """gfx1151 asks for 16 waves exactly at head dim 64 with K rows of 3 KB and
    more (48 K / V heads and up); gfx1100 never does."""
    cfg = get_sage_fwd_configs(block_m=BLOCK_M, block_n=BLOCK_N)
    waves = {
        (heads, d): _gfx11_kernel_options(cfg, False, d, heads).get("num_waves")
        for heads, d in ((48, 64), (64, 64), (24, 64), (40, 64), (48, 128))
    }
    if arch_info.get_arch() == "gfx1151":
        assert waves == {
            (48, 64): 16,
            (64, 64): 16,
            (24, 64): None,
            (40, 64): None,
            (48, 128): None,
        }
    else:
        assert all(w is None for w in waves.values())


def test_quantization_and_path_are_deterministic():
    """Two runs give bit-identical results: the K smoothing mean is a fixed-order
    sum, and the kernel has no atomics."""
    q, k, v = _inputs(1, 2117, 2117, 8, 8, 128, seed=3)
    runs = [
        sage_quant_gfx11(q, k, v, BLKQ=BLOCK_M, BLKK=BLOCK_N, return_lse=True)
        for _ in range(2)
    ]
    for a, b in zip(*runs):
        assert torch.equal(a, b)
    outs = [
        fav3_sage_wrapper_func(q, k, v, causal=False, return_lse=True) for _ in range(2)
    ]
    assert torch.equal(outs[0][0], outs[1][0]) and torch.equal(outs[0][1], outs[1][1])


def test_fused_quant_matches_sage_quant():
    """sage_quant_gfx11 reproduces sage_quant's int8 Q and scales; its K differs
    only by the fp32 instead of f16 mean subtraction; V^T equals the transposed V."""
    q, k, v = _inputs(1, 2048, 2048, 8, 2, 128, seed=4)
    q8, qs, k8, ks, v16, _vs = _quant(q, k, v)
    fq8, fqs, fk8, fks, fvt = sage_quant_gfx11(q, k, v, BLKQ=BLOCK_M, BLKK=BLOCK_N)
    assert torch.equal(fq8, q8) and torch.equal(fqs, qs)
    assert torch.equal(fvt, sage_v_transposed_gfx11(v16, BLOCK_N))
    assert (fk8 != k8).float().mean() < 0.02
    torch.testing.assert_close(fks, ks, atol=0, rtol=2e-3)


def test_route_from_fav3_sage_wrapper():
    """The public wrapper runs the FlyDSL kernel on gfx11 (bf16 output like the
    Triton path) and the Triton kernel with the env variable off."""
    q, k, v = _inputs(1, 1000, 1000, 8, 8, 128, seed=1)
    ref = _reference(q, k, v, False)
    out, lse = fav3_sage_wrapper_func(q, k, v, causal=False, return_lse=True)
    tri, tri_lse = _with_route_off(
        lambda: fav3_sage_wrapper_func(q, k, v, causal=False, return_lse=True)
    )
    assert out.dtype == tri.dtype == torch.bfloat16
    # The gfx11 path quantizes with sage_quant_gfx11 (K mean in fp32, sage_quant
    # in f16), so the two outputs differ in the quantization, not in the kernel.
    assert _cos(out, tri) >= 0.9995
    assert _cos(out, ref) >= 0.999 and _cos(out, ref) >= _cos(tri, ref) - 2e-4
    qb, kb = q.transpose(1, 2).float(), k.transpose(1, 2).float()
    ref_lse = torch.logsumexp(qb @ kb.transpose(-1, -2) * 128**-0.5, dim=-1)
    torch.testing.assert_close(lse, tri_lse, atol=2e-2, rtol=0)
    torch.testing.assert_close(lse, ref_lse, atol=2e-2, rtol=0)


def test_route_from_fav3_sage_func():
    """fav3_sage_func with pre-quantized inputs takes the kernel on gfx11."""
    q, k, v = _inputs(1, 2048, 2048, 4, 4, 128, seed=2)
    q8, qs, k8, ks, v16, vs = _quant(q, k, v)
    cfg = get_sage_fwd_configs(block_m=BLOCK_M, block_n=BLOCK_N)
    out, _ = fav3_sage_func(
        q8, k8, v16, qs, ks, vs, causal=False, layout="bshd", config=cfg
    )
    direct = flydsl_sage_attn_gfx11(
        q8,
        qs,
        k8,
        ks,
        sage_v_transposed_gfx11(v16, BLOCK_N),
        block_m=BLOCK_M,
        block_n=BLOCK_N,
        v_transposed=True,
        out_dtype=torch.bfloat16,
    )
    torch.testing.assert_close(out, direct, atol=0, rtol=0)


@pytest.mark.parametrize(
    "which, mutate, message",
    [
        ("q", lambda t: t.float(), "must be int8"),
        ("v", lambda t: t.float(), "must be f16 or bf16"),
        ("v", lambda t: t[..., :-1].contiguous(), "padded"),
        ("k", lambda t: t[:, :, :3].contiguous(), "head count dividing"),
        ("q", lambda t: t.transpose(1, 2).contiguous().transpose(1, 2), "contiguous"),
        ("lse", lambda t: t[:, :, :-1], "lse must be"),
    ],
)
def test_rejects_bad_inputs(which, mutate, message):
    q, k, v = _inputs(1, 256, 256, 4, 4, 128)
    q8, qs, k8, ks, v16, _vs = _quant(q, k, v)
    tensors = {
        "q": q8,
        "k": k8,
        "v": sage_v_transposed_gfx11(v16, BLOCK_N),
        "lse": torch.empty((1, 4, 256), dtype=torch.float32, device="cuda"),
    }
    tensors[which] = mutate(tensors[which])
    with pytest.raises(ValueError, match=message):
        flydsl_sage_attn_gfx11(
            tensors["q"],
            qs,
            tensors["k"],
            ks,
            tensors["v"],
            block_m=BLOCK_M,
            block_n=BLOCK_N,
            v_transposed=True,
            return_lse=which == "lse",
            lse=tensors["lse"] if which == "lse" else None,
        )
