# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import triton
import triton.language as tl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_fused_qk_norm_rope_cached_repr = make_kernel_repr(
    "_fused_qk_norm_rope_cached_kernel",
    ["BLOCK_H", "BLOCK_D", "INTERLEAVED", "CACHE_COMPLEX"],
)


@triton.jit(repr=_fused_qk_norm_rope_cached_repr)
def _fused_qk_norm_rope_cached_kernel(
    q_ptr,
    k_ptr,
    q_out_ptr,
    k_out_ptr,
    qw_ptr,
    kw_ptr,
    cache_ptr,
    HQ,
    HK,
    D,
    ROT,
    stride_q_tok,
    stride_k_tok,
    stride_q_out_tok,
    stride_k_out_tok,
    stride_cache_tok,
    q_eps,
    k_eps,
    INTERLEAVED: tl.constexpr,
    CACHE_COMPLEX: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Per-head RMSNorm then partial NeoX or interleaved RoPE on q and k.

    One program owns a token. Q and K may have different head counts and may
    write to separate outputs. The token's cos/sin row is reused across heads.
    """
    tok = tl.program_id(0)
    heads = tl.arange(0, BLOCK_H)
    dims = tl.arange(0, BLOCK_D)
    dim_mask = dims < D
    offs = heads[:, None] * D + dims[None, :]

    half = ROT // 2
    rotate = dims < ROT
    if INTERLEAVED:
        pair = dims // 2
        if CACHE_COMPLEX:
            cos = tl.load(
                cache_ptr + tok * stride_cache_tok + pair * 2,
                mask=rotate,
                other=1.0,
            ).to(tl.float32)
            sin = tl.load(
                cache_ptr + tok * stride_cache_tok + pair * 2 + 1,
                mask=rotate,
                other=0.0,
            ).to(tl.float32)
        else:
            cos = tl.load(
                cache_ptr + tok * stride_cache_tok + pair,
                mask=rotate,
                other=1.0,
            ).to(tl.float32)
            sin = tl.load(
                cache_ptr + tok * stride_cache_tok + half + pair,
                mask=rotate,
                other=0.0,
            ).to(tl.float32)
        odd = dims % 2 == 1
        partner = tl.where(odd, dims - 1, dims + 1)
        sign = tl.where(odd, 1.0, -1.0)
    else:
        # NeoX rotate-half: both halves reuse one cos/sin value per pair.
        front = tl.arange(0, BLOCK_D) % half
        cos = tl.load(
            cache_ptr + tok * stride_cache_tok + front,
            mask=rotate,
            other=1.0,
        ).to(tl.float32)
        sin = tl.load(
            cache_ptr + tok * stride_cache_tok + half + front,
            mask=rotate,
            other=0.0,
        ).to(tl.float32)
        upper = dims >= half
        partner = tl.where(upper, dims - half, dims + half)
        sign = tl.where(upper, 1.0, -1.0)

    # Lanes outside the rotated subspace have no partner; clamp them in range
    # and drop the result below rather than masking every use.
    partner = tl.where(rotate, partner, 0)

    q_base = q_ptr + tok * stride_q_tok
    q_out_base = q_out_ptr + tok * stride_q_out_tok
    q_mask = (heads < HQ)[:, None] & dim_mask[None, :]
    q = tl.load(q_base + offs, mask=q_mask, other=0.0).to(tl.float32)
    q_rstd = tl.rsqrt(tl.sum(q * q, axis=1) / D + q_eps)
    qw = tl.load(qw_ptr + dims, mask=dim_mask, other=0.0).to(tl.float32)
    q_normed = q * q_rstd[:, None] * qw[None, :]
    qp = tl.load(
        q_base + heads[:, None] * D + partner[None, :],
        mask=q_mask,
        other=0.0,
    ).to(tl.float32)
    qwp = tl.load(qw_ptr + partner, mask=dim_mask, other=0.0).to(tl.float32)
    q_normed_p = qp * q_rstd[:, None] * qwp[None, :]
    q_rotated = q_normed * cos[None, :] + sign[None, :] * q_normed_p * sin[None, :]
    q_out = tl.where(rotate[None, :], q_rotated, q_normed)
    tl.store(
        q_out_base + offs,
        q_out.to(q_out_base.dtype.element_ty),
        mask=q_mask,
    )

    k_base = k_ptr + tok * stride_k_tok
    k_out_base = k_out_ptr + tok * stride_k_out_tok
    k_mask = (heads < HK)[:, None] & dim_mask[None, :]
    k = tl.load(k_base + offs, mask=k_mask, other=0.0).to(tl.float32)
    k_rstd = tl.rsqrt(tl.sum(k * k, axis=1) / D + k_eps)
    kw = tl.load(kw_ptr + dims, mask=dim_mask, other=0.0).to(tl.float32)
    k_normed = k * k_rstd[:, None] * kw[None, :]
    kp = tl.load(
        k_base + heads[:, None] * D + partner[None, :],
        mask=k_mask,
        other=0.0,
    ).to(tl.float32)
    kwp = tl.load(kw_ptr + partner, mask=dim_mask, other=0.0).to(tl.float32)
    k_normed_p = kp * k_rstd[:, None] * kwp[None, :]
    k_rotated = k_normed * cos[None, :] + sign[None, :] * k_normed_p * sin[None, :]
    k_out = tl.where(rotate[None, :], k_rotated, k_normed)
    tl.store(
        k_out_base + offs,
        k_out.to(k_out_base.dtype.element_ty),
        mask=k_mask,
    )
