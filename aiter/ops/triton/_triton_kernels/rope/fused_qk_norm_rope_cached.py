# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import triton
import triton.language as tl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_fused_qk_norm_rope_cached_repr = make_kernel_repr(
    "_fused_qk_norm_rope_cached_kernel",
    [
        "BLOCK_H",
        "BLOCK_D",
        "INTERLEAVED",
        "CACHE_COMPLEX",
        "SAME_QK_CONFIG",
        "IN_PLACE",
    ],
)


@triton.jit
def _norm_rope_one(
    base,
    out_base,
    weight_ptr,
    head_count,
    D,
    epsilon,
    heads,
    dims,
    dim_mask,
    offsets,
    partner,
    rotate,
    cos,
    sin,
    sign,
):
    mask = (heads < head_count)[:, None] & dim_mask[None, :]
    values = tl.load(base + offsets, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(values * values, axis=1) / D + epsilon)
    weight = tl.load(weight_ptr + dims, mask=dim_mask, other=0.0).to(tl.float32)
    normed = values * rstd[:, None] * weight[None, :]

    partner_values = tl.load(
        base + heads[:, None] * D + partner[None, :],
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    partner_weight = tl.load(weight_ptr + partner, mask=dim_mask, other=0.0).to(
        tl.float32
    )
    normed_partner = partner_values * rstd[:, None] * partner_weight[None, :]
    rotated = normed * cos[None, :] + sign[None, :] * normed_partner * sin[None, :]
    output = tl.where(rotate[None, :], rotated, normed)
    tl.store(
        out_base + offsets,
        output.to(out_base.dtype.element_ty),
        mask=mask,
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
    SAME_QK_CONFIG: tl.constexpr,
    IN_PLACE: tl.constexpr,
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

    q_out_base = (
        q_ptr + tok * stride_q_tok if IN_PLACE else q_out_ptr + tok * stride_q_out_tok
    )
    k_out_base = (
        k_ptr + tok * stride_k_tok if IN_PLACE else k_out_ptr + tok * stride_k_out_tok
    )

    _norm_rope_one(
        q_ptr + tok * stride_q_tok,
        q_out_base,
        qw_ptr,
        HQ,
        D,
        q_eps,
        heads,
        dims,
        dim_mask,
        offs,
        partner,
        rotate,
        cos,
        sin,
        sign,
    )
    _norm_rope_one(
        k_ptr + tok * stride_k_tok,
        k_out_base,
        kw_ptr,
        HQ if SAME_QK_CONFIG else HK,
        D,
        q_eps if SAME_QK_CONFIG else k_eps,
        heads,
        dims,
        dim_mask,
        offs,
        partner,
        rotate,
        cos,
        sin,
        sign,
    )
