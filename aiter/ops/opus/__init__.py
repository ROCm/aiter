# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Public OPUS GEMM/BMM interfaces backed by shared exact-kid launchers."""

from __future__ import annotations

import torch
from torch import Tensor

from .dispatch import _opus_dispatch
from .gemm_op_a4w4_grouped import k_grouped_mxfp4_gemm_tn_contiguous
from .gemm_op_a8w8_blockscale_grouped import (
    grouped_fp8_blockscale_gemm_nn,
    grouped_fp8_blockscale_gemm_nt,
    grouped_fp8_blockscale_gemm_tn,
    k_grouped_fp8_blockscale_gemm_tn_contiguous,
    m_grouped_fp8_blockscale_gemm_nn_contiguous,
    m_grouped_fp8_blockscale_gemm_nt_contiguous,
    m_grouped_fp8_blockscale_gemm_nt_masked,
)
from .gemm_op_a16w16_grouped import (
    get_mk_alignment_for_contiguous_layout,
    grouped_bf16_gemm_nn,
    grouped_bf16_gemm_nt,
    grouped_bf16_gemm_tn,
    k_grouped_bf16_gemm_tn_contiguous,
    m_grouped_bf16_gemm_nn_contiguous,
    m_grouped_bf16_gemm_nt_contiguous,
    m_grouped_bf16_gemm_nt_masked,
)


def opus_gemm(
    XQ: Tensor,
    WQ: Tensor,
    Y: Tensor,
    *,
    kid: int,
    family: str,
    layout: str = "plain",
    x_scale: Tensor | None = None,
    w_scale: Tensor | None = None,
    bias: Tensor | None = None,
    split_k: int = 0,
    workspace: Tensor | None = None,
) -> Tensor:
    """Launch logical 2D ``[M,K] x [N,K] -> [M,N]`` by exact ``kid``.

    ``Y`` is caller-owned and returned. ``layout='bpreshuffle'`` declares a
    transformed WQ content layout that Tensor metadata cannot prove.
    """
    return _opus_dispatch(
        "opus_gemm",
        2,
        XQ,
        WQ,
        Y,
        kid=kid,
        family=family,
        layout=layout,
        x_scale=x_scale,
        w_scale=w_scale,
        bias=bias,
        split_k=split_k,
        workspace=workspace,
    )


def opus_bmm(
    XQ: Tensor,
    WQ: Tensor,
    Y: Tensor,
    *,
    kid: int,
    family: str,
    layout: str = "plain",
    x_scale: Tensor | None = None,
    w_scale: Tensor | None = None,
    bias: Tensor | None = None,
    split_k: int = 0,
    workspace: Tensor | None = None,
) -> Tensor:
    """Launch batch-first ``[B,M,K] x [B,N,K] -> [B,M,N]`` by exact kid."""
    return _opus_dispatch(
        "opus_bmm",
        3,
        XQ,
        WQ,
        Y,
        kid=kid,
        family=family,
        layout=layout,
        x_scale=x_scale,
        w_scale=w_scale,
        bias=bias,
        split_k=split_k,
        workspace=workspace,
    )


def gemm_a16w16_opus(
    A: Tensor,
    B: Tensor,
    bias: Tensor | None = None,
    dtype: torch.dtype = torch.bfloat16,
    *,
    kernelId: int | None = None,
    splitK: int | None = None,
    out: Tensor | None = None,
) -> Tensor:
    """Run the legacy shape-driven A16W16 OPUS selection path."""
    from .gemm_op_a16w16 import gemm_a16w16_opus as _impl

    return _impl(
        A,
        B,
        bias,
        dtype,
        kernelId=kernelId,
        splitK=splitK,
        out=out,
    )


def gemm_a16w16_layout_opus(
    XQ: Tensor,
    WQ: Tensor,
    bias: Tensor | None = None,
    dtype: torch.dtype = torch.bfloat16,
    *,
    kernelId: int | None = None,
    out: Tensor | None = None,
    accumulate: bool = False,
) -> Tensor:
    """Run the gfx950 BF16 GEMM on NT (tuned path) / NN / TT / TN operands (kid picked by shape);
    TN also writes FP32, or with ``accumulate`` adds into an fp32 ``out``."""
    from .gemm_op_a16w16 import gemm_a16w16_layout_opus as _impl

    return _impl(XQ, WQ, bias, dtype, kernelId=kernelId, out=out, accumulate=accumulate)


def gemm_a8w8_blockscale_opus(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    dtype: torch.dtype = torch.bfloat16,
    *,
    kernelId: int | None = None,
    out: Tensor | None = None,
) -> Tensor:
    """Run the gfx950 MXFP8 NT / NN / TT / TN plain-B blockscale GEMM (kid picked by shape)."""
    from .gemm_op_a8w8 import gemm_a8w8_blockscale_opus as _impl

    return _impl(XQ, WQ, x_scale, w_scale, dtype, kernelId=kernelId, out=out)


def gemm_a8w8_mxfp8_opus(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    dtype: torch.dtype = torch.bfloat16,
    *,
    kernelId: int | None = None,
    out: Tensor | None = None,
) -> Tensor:
    """Run the gfx950 MXFP8 1x32 GEMM on plain NT / NN / TT / TN operands (kid picked by shape)."""
    from .gemm_op_a8w8 import gemm_a8w8_mxfp8_opus as _impl

    return _impl(XQ, WQ, x_scale, w_scale, dtype, kernelId=kernelId, out=out)


def gemm_afp4wfp4_opus(
    x: Tensor,
    w: Tensor,
    x_scales: Tensor,
    w_scales: Tensor,
    dtype: torch.dtype | None = torch.bfloat16,
    y: Tensor | None = None,
    kernelId: int | None = None,
    splitK: int | None = None,
) -> Tensor:
    """Run the gfx950 A4W4 plain (row-major MXFP4) OPUS GEMM: one more backend
    next to Triton ``gemm_afp4wfp4`` (same operands, bf16 output only, no
    ``config`` / ``skip_reduce`` / ``backend``), not a replacement of it.
    Opt-in: no aiter op selects it by default."""
    from .gemm_op_a4w4 import gemm_afp4wfp4_opus as _impl

    return _impl(x, w, x_scales, w_scales, dtype, y, kernelId, splitK)


__all__ = [
    "gemm_a8w8_blockscale_opus",
    "gemm_a8w8_mxfp8_opus",
    "gemm_a16w16_layout_opus",
    "gemm_a16w16_opus",
    "gemm_afp4wfp4_opus",
    "get_mk_alignment_for_contiguous_layout",
    "grouped_bf16_gemm_nn",
    "grouped_bf16_gemm_nt",
    "grouped_bf16_gemm_tn",
    "grouped_fp8_blockscale_gemm_nn",
    "grouped_fp8_blockscale_gemm_nt",
    "grouped_fp8_blockscale_gemm_tn",
    "k_grouped_bf16_gemm_tn_contiguous",
    "k_grouped_fp8_blockscale_gemm_tn_contiguous",
    "k_grouped_mxfp4_gemm_tn_contiguous",
    "m_grouped_bf16_gemm_nn_contiguous",
    "m_grouped_bf16_gemm_nt_contiguous",
    "m_grouped_bf16_gemm_nt_masked",
    "m_grouped_fp8_blockscale_gemm_nn_contiguous",
    "m_grouped_fp8_blockscale_gemm_nt_contiguous",
    "m_grouped_fp8_blockscale_gemm_nt_masked",
    "opus_bmm",
    "opus_gemm",
]
