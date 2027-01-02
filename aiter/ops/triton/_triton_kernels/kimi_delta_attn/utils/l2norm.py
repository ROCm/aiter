# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Adapted from flash-linear-attention: Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

"""L2 normalization utilities for chunk_delta_attn kernels."""

import torch
import triton
import triton.language as tl

from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

# Default forward-kernel tile config (MBLOCK=32, num_warps=4): a robust
# choice across the supported head dimensions D in {64, 128, 256, 512}.
_L2NORM_FWD_BT = 32
_L2NORM_FWD_NUM_WARPS = 4


@triton.jit
def l2norm_fwd_kernel1(
    X,
    Y,
    Rstd,
    eps,
    stride_x,
    D,
    BD: tl.constexpr,
    STORE_RSTD: tl.constexpr,
):
    """L2 normalize per row, D > 512 (one row per program)."""
    # int64 row index: T * D can pass 2**31 for long flattened inputs.
    i_t = tl.program_id(0).to(tl.int64)
    X += i_t * stride_x
    Y += i_t * D
    cols = tl.arange(0, BD)
    mask = cols < D
    b_x = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)
    b_rstd = tl.rsqrt(tl.sum(b_x * b_x) + eps)
    b_y = b_x * b_rstd
    tl.store(Y + cols, b_y.to(Y.dtype.element_ty), mask=mask)
    if STORE_RSTD:
        tl.store(Rstd + i_t, b_rstd)


@triton.jit
def l2norm_fwd_kernel(
    X,
    Y,
    Rstd,
    eps,
    T,
    stride_x,
    D: tl.constexpr,
    BD: tl.constexpr,
    BT: tl.constexpr,
    STORE_RSTD: tl.constexpr,
):
    """L2 normalize per row, D <= 512 (BT rows per program)."""
    # int64 before the `D *` scale below: q/k arrive flattened to [B*T*H, D], so
    # the element index passes 2**31 at roughly 262k tokens for a 64-head model
    # with D=128, and an int32 product wraps to a negative offset.
    xoffset = tl.program_id(0).to(tl.int64) * BT
    row_idx = xoffset + tl.arange(0, BT)[:, None]
    xmask = row_idx < T
    col_idx = tl.arange(0, BD)[None, :]
    cmask = col_idx < D
    mask = xmask & cmask
    x = tl.load(X + col_idx + stride_x * row_idx, mask=mask, other=0.0).to(tl.float32)
    sumsq = tl.sum(tl.where(xmask, x * x, 0.0), axis=1)
    rstd = tl.rsqrt(sumsq + eps)
    y = x * rstd[:, None]
    tl.store(Y + col_idx + D * row_idx, y.to(Y.dtype.element_ty), mask=mask)
    if STORE_RSTD:
        row1d = xoffset + tl.arange(0, BT)
        tl.store(Rstd + row1d, rstd, mask=row1d < T)


# The same kernel, compiled once for every row count. The one above specializes T,
# so the first row count of a new class (T % 16 == 0, T == 1, other) compiles while
# a server runs. l2norm_fwd uses this one on gfx942 and gfx950 for 16-bit data at
# D 64 and 128, where specializing on T % 16 == 0 changes no code. Elsewhere it can
# shorten the code, so T stays specialized there.
l2norm_fwd_kernel_any_t = triton.jit(
    l2norm_fwd_kernel.fn,
    do_not_specialize=["T"],
    repr=make_kernel_repr("l2norm_fwd_kernel_any_t", ["D", "BD", "BT", "STORE_RSTD"]),
)


def l2norm_fwd(
    x: torch.Tensor,
    eps: float = 1e-6,
    output_dtype: torch.dtype | None = None,
    *,
    need_rstd: bool = False,
):
    """
    Forward pass for L2 normalization.

    Args:
        x: Input tensor of shape ``[..., D]``. The last dim must have stride 1.
        eps: Numerical-stability constant. Default ``1e-6``.
        output_dtype: Output dtype. ``None`` (default) keeps input dtype.
        need_rstd: If ``True``, also return the per-row reciprocal-std
            tensor. Default ``False`` (inference path).

    Returns:
        ``(y, rstd)`` where ``rstd`` is ``None`` when ``need_rstd=False``.
    """
    x_shape_og = x.shape
    # The kernels take the row stride of x, so strided views need no copy.
    x = x.reshape(-1, x.shape[-1])
    assert x.stride(-1) == 1, "l2norm_fwd expects a unit stride on the last dim"
    T, D = x.shape[0], x.shape[-1]
    y = torch.empty(
        (T, D),
        dtype=x.dtype if output_dtype is None else output_dtype,
        device=x.device,
    )
    MAX_FUSED_SIZE = 65536 // x.element_size()
    BD = min(MAX_FUSED_SIZE, triton.next_power_of_2(D))
    if D > BD:
        raise RuntimeError("This layer doesn't support feature dim >= 64KB.")

    if need_rstd:
        rstd = torch.empty((T,), dtype=torch.float32, device=x.device)
    else:
        rstd = y  # placeholder; STORE_RSTD=False → never dereferenced

    if D <= 512:
        BT = _L2NORM_FWD_BT
        any_t = (
            D in (64, 128)
            and x.element_size() == y.element_size() == 2
            and get_arch() in ("gfx942", "gfx950")
        )
        kernel = l2norm_fwd_kernel_any_t if any_t else l2norm_fwd_kernel
        kernel[(triton.cdiv(T, BT),)](
            x,
            y,
            rstd,
            eps,
            T,
            x.stride(0),
            D,
            BD,
            BT,
            STORE_RSTD=need_rstd,
            num_warps=_L2NORM_FWD_NUM_WARPS,
        )
    else:
        l2norm_fwd_kernel1[(T,)](
            x,
            y,
            rstd,
            eps,
            x.stride(0),
            D,
            BD,
            STORE_RSTD=need_rstd,
        )

    if need_rstd:
        return y.view(x_shape_og), rstd.view(x_shape_og[:-1])
    return y.view(x_shape_og), None
