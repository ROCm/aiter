# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aiter.ops.triton.rope.fused_qk_norm_rope_cached import fused_qk_norm_rope_cached


def reference(q, k, qw, kw, cache, eps):
    """The unfused expression: per-head RMSNorm, then partial NeoX RoPE."""

    def rope(x, w):
        d = x.shape[-1]
        x = torch.nn.functional.rms_norm(x, (d,), w, eps)
        rot = cache.shape[-1]
        half = rot // 2
        cos_h, sin_h = cache.split(half, dim=-1)
        cos = torch.cat((cos_h, cos_h), dim=-1).unsqueeze(1)
        sin = torch.cat((sin_h, sin_h), dim=-1).unsqueeze(1)
        x_rot, x_pass = x[..., :rot], x[..., rot:]
        x1, x2 = torch.chunk(x_rot, 2, dim=-1)
        rotated = x_rot * cos + torch.cat((-x2, x1), dim=-1) * sin
        return torch.cat((rotated, x_pass), dim=-1)

    return rope(q, qw), rope(k, kw)


def reference_interleaved(q, k, qw, kw, cache, q_eps, k_eps):
    """Per-head RMSNorm followed by adjacent-pair complex RoPE."""

    def rope(x, weight, epsilon):
        dim = x.shape[-1]
        normed = torch.nn.functional.rms_norm(
            x.float(), (dim,), weight.float(), epsilon
        )
        if cache.is_complex():
            freqs = cache
        else:
            half = cache.shape[-1] // 2
            cos, sin = cache.split(half, dim=-1)
            freqs = torch.complex(cos.float(), sin.float())
        token_shape = x.shape[:-2]
        if tuple(freqs.shape[:-1]) != token_shape:
            freqs = freqs.reshape(*token_shape, freqs.shape[-1])
        while freqs.ndim < normed.ndim - 1:
            freqs = freqs.unsqueeze(0)
        freqs = freqs.unsqueeze(-2)
        rotary_dim = 2 * freqs.shape[-1]
        rotary, tail = normed[..., :rotary_dim], normed[..., rotary_dim:]
        rotary = torch.view_as_complex(rotary.reshape(*rotary.shape[:-1], -1, 2))
        rotary = torch.view_as_real(rotary * freqs).flatten(-2)
        return torch.cat((rotary, tail), dim=-1).to(x.dtype)

    return rope(q, qw, q_eps), rope(k, kw, k_eps)


def make(T, H, D, R, dtype, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(T, H, D, generator=g, device="cuda", dtype=dtype)
    k = torch.randn(T, H, D, generator=g, device="cuda", dtype=dtype)
    qw = torch.randn(D, generator=g, device="cuda", dtype=dtype)
    kw = torch.randn(D, generator=g, device="cuda", dtype=dtype)
    ang = torch.randn(T, R // 2, generator=g, device="cuda", dtype=torch.float32)
    cache = torch.cat((ang.cos(), ang.sin()), dim=-1).to(dtype)
    return q, k, qw, kw, cache


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "T,H,D,R",
    [
        (128, 56, 128, 96),  # MiniMax-H3: 0.75 partial rotary, 56 heads
        (1, 56, 128, 96),  # single token
        (77, 7, 128, 96),  # one Ulysses-8 head slice, ragged token count
        (64, 8, 64, 64),  # full rotary
        (64, 8, 128, 64),  # half rotary
        (33, 3, 32, 16),  # small and non-power-of-two head count
    ],
)
def test_matches_norm_then_rope(dtype, T, H, D, R):
    q, k, qw, kw, cache = make(T, H, D, R, dtype)
    wq, wk = reference(q.clone(), k.clone(), qw, kw, cache, 1e-5)
    gq, gk = fused_qk_norm_rope_cached(q, k, qw, kw, cache, eps=1e-5)
    tol = 3e-2 if dtype is torch.bfloat16 else 2e-5
    torch.testing.assert_close(gq.float(), wq.float(), atol=tol, rtol=tol)
    torch.testing.assert_close(gk.float(), wk.float(), atol=tol, rtol=tol)


def test_q_and_k_use_their_own_weights():
    """A kernel that applied q_weight to both would pass every symmetric test."""
    q, k, qw, kw, cache = make(16, 4, 128, 96, torch.float32)
    kw = kw * 3.0
    wq, wk = reference(q.clone(), k.clone(), qw, kw, cache, 1e-5)
    gq, gk = fused_qk_norm_rope_cached(q, k, qw, kw, cache, eps=1e-5)
    torch.testing.assert_close(gq, wq, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(gk, wk, atol=2e-5, rtol=2e-5)
    assert not torch.allclose(gq, gk)


def test_untouched_tail_is_passed_through():
    """Dims beyond the rotated width get the norm but no rotation."""
    q, k, qw, kw, cache = make(16, 4, 128, 96, torch.float32)
    q0 = q.clone()
    fused_qk_norm_rope_cached(q, k, qw, kw, cache, eps=1e-5)
    normed = torch.nn.functional.rms_norm(q0, (128,), qw, 1e-5)
    torch.testing.assert_close(q[..., 96:], normed[..., 96:], atol=2e-5, rtol=2e-5)


def test_operates_on_strided_views_of_a_packed_qkv():
    """q and k are slices of one qkv projection; the op must work in place on
    those views, since materialising them is the copy it exists to avoid."""
    T, H, D, R = 64, 8, 128, 96
    inner = H * D
    qkv = torch.randn(T, 3 * inner, device="cuda", dtype=torch.float32)
    ref_qkv = qkv.clone()
    q, k, _ = qkv.split(inner, dim=-1)
    q, k = q.view(T, H, D), k.view(T, H, D)
    assert not q.is_contiguous()
    _, _, qw, kw, cache = make(T, H, D, R, torch.float32)

    rq, rk, _ = ref_qkv.split(inner, dim=-1)
    wq, wk = reference(rq.view(T, H, D), rk.view(T, H, D), qw, kw, cache, 1e-5)
    fused_qk_norm_rope_cached(q, k, qw, kw, cache, eps=1e-5)

    torch.testing.assert_close(q, wq, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(k, wk, atol=2e-5, rtol=2e-5)
    # v must be untouched.
    torch.testing.assert_close(qkv[:, 2 * inner :], ref_qkv[:, 2 * inner :])


@pytest.mark.parametrize("cache_layout", ["complex_4d", "complex_flat", "real_4d"])
def test_interleaved_4d_unequal_heads_out_of_place(cache_layout):
    """Z-Image path: [B,S,H,D], adjacent pairs, complex cache and Hq != Hk."""
    B, S, Hq, Hk, D = 2, 17, 30, 8, 128
    generator = torch.Generator(device="cuda").manual_seed(7)
    q = torch.randn(
        B, S, Hq, D, generator=generator, device="cuda", dtype=torch.bfloat16
    )
    k = torch.randn(
        B, S, Hk, D, generator=generator, device="cuda", dtype=torch.bfloat16
    )
    q_weight = torch.randn(D, generator=generator, device="cuda", dtype=torch.bfloat16)
    k_weight = torch.randn(D, generator=generator, device="cuda", dtype=torch.bfloat16)
    angles = torch.randn(
        B, S, D // 2, generator=generator, device="cuda", dtype=torch.float32
    )
    complex_cache = torch.polar(torch.ones_like(angles), angles).contiguous()
    if cache_layout == "complex_4d":
        cache = complex_cache
    elif cache_layout == "complex_flat":
        cache = complex_cache.view(B * S, D // 2)
    else:
        cache = torch.cat((complex_cache.real, complex_cache.imag), dim=-1).to(
            torch.bfloat16
        )

    q_before, k_before = q.clone(), k.clone()
    q_out, k_out = torch.empty_like(q), torch.empty_like(k)
    q_eps, k_eps = 3e-2, 2e-1
    got_q, got_k = fused_qk_norm_rope_cached(
        q,
        k,
        q_weight,
        k_weight,
        cache,
        rope_style="interleaved",
        q_eps=q_eps,
        k_eps=k_eps,
        q_out=q_out,
        k_out=k_out,
    )
    want_q, want_k = reference_interleaved(
        q_before, k_before, q_weight, k_weight, cache, q_eps, k_eps
    )

    assert got_q.data_ptr() == q_out.data_ptr()
    assert got_k.data_ptr() == k_out.data_ptr()
    assert torch.equal(q, q_before) and torch.equal(k, k_before)
    torch.testing.assert_close(got_q.float(), want_q.float(), atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(got_k.float(), want_k.float(), atol=3e-2, rtol=3e-2)


def test_interleaved_partial_rope_preserves_normalized_tail():
    T, Hq, Hk, D, R = 19, 7, 3, 128, 96
    generator = torch.Generator(device="cuda").manual_seed(11)
    q = torch.randn(T, Hq, D, generator=generator, device="cuda", dtype=torch.float32)
    k = torch.randn(T, Hk, D, generator=generator, device="cuda", dtype=torch.float32)
    q_before, k_before = q.clone(), k.clone()
    q_weight = torch.randn(D, generator=generator, device="cuda")
    k_weight = torch.randn(D, generator=generator, device="cuda")
    angles = torch.randn(T, R // 2, generator=generator, device="cuda")
    cache = torch.cat((angles.cos(), angles.sin()), dim=-1)

    got_q, got_k = fused_qk_norm_rope_cached(
        q,
        k,
        q_weight,
        k_weight,
        cache,
        rope_style="interleaved",
    )
    want_q, want_k = reference_interleaved(
        q_before, k_before, q_weight, k_weight, cache, 1e-5, 1e-5
    )
    torch.testing.assert_close(got_q, want_q, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(got_k, want_k, atol=2e-5, rtol=2e-5)


def test_mixed_qk_and_fp32_weight_dtypes():
    T, H, D, R = 13, 4, 64, 32
    q, _, q_weight, _, cache = make(T, H, D, R, torch.bfloat16, seed=13)
    _, k, _, k_weight, _ = make(T, H, D, R, torch.float32, seed=17)
    q_weight = q_weight.float()
    k_before = k.clone()
    q_before = q.clone()

    got_q, got_k = fused_qk_norm_rope_cached(
        q, k, q_weight, k_weight, cache.float(), eps=1e-5
    )
    want_q, want_k = reference(
        q_before, k_before, q_weight, k_weight, cache.float(), 1e-5
    )
    torch.testing.assert_close(got_q.float(), want_q.float(), atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(got_k, want_k, atol=2e-5, rtol=2e-5)


def test_flattenable_4d_slices():
    B, S, H, D, R = 1, 17, 8, 128, 96
    q_full, k_full, q_weight, k_weight, cache_full = make(
        32, H, D, R, torch.float32, seed=19
    )
    q = q_full.view(B, 32, H, D)[:, :S]
    k = k_full.view(B, 32, H, D)[:, :S]
    cache = cache_full.view(B, 32, R)[:, :S]
    q_before, k_before = q.clone(), k.clone()

    got_q, got_k = fused_qk_norm_rope_cached(q, k, q_weight, k_weight, cache)
    want_q, want_k = reference(
        q_before.view(B * S, H, D),
        k_before.view(B * S, H, D),
        q_weight,
        k_weight,
        cache.view(B * S, R),
        1e-5,
    )
    torch.testing.assert_close(got_q.view(B * S, H, D), want_q, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(got_k.view(B * S, H, D), want_k, atol=2e-5, rtol=2e-5)


def test_rejects_overlapping_outputs():
    q, k, q_weight, k_weight, cache = make(8, 4, 128, 96, torch.bfloat16)
    shared = torch.empty_like(q)
    with pytest.raises(AssertionError, match="q_out and k_out must not overlap"):
        fused_qk_norm_rope_cached(
            q, k, q_weight, k_weight, cache, q_out=shared, k_out=shared
        )


def test_rejects_partial_output_source_alias():
    q, k, q_weight, k_weight, cache = make(8, 4, 128, 96, torch.bfloat16)
    storage = torch.empty(q.numel() + 1, device="cuda", dtype=q.dtype)
    q = storage[:-1].view_as(q)
    q_out = storage[1:].view_as(q)

    with pytest.raises(AssertionError, match="q_out may only alias q exactly"):
        fused_qk_norm_rope_cached(q, k, q_weight, k_weight, cache, q_out=q_out)


def test_rejects_output_aliasing_other_source():
    q, k, q_weight, k_weight, cache = make(8, 4, 128, 96, torch.bfloat16)

    with pytest.raises(AssertionError, match="q_out must not overlap k"):
        fused_qk_norm_rope_cached(q, k, q_weight, k_weight, cache, q_out=k, k_out=q)
