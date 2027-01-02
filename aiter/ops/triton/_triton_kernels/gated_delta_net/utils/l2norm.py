# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Adapted from flash-linear-attention: Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

"""
L2 normalization utilities for Triton kernels.

This module provides efficient L2 normalization operations implemented in Triton,
supporting both forward and backward passes.
"""

import torch
import triton
import triton.language as tl
from torch import nn

from aiter.ops.triton._triton_kernels.gated_delta_net.gated_delta_rule_utils import (
    IS_AMD,
    autotune_cache_kwargs,
    input_guard,
)
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr
from aiter.ops.triton.utils.tuned_config_utils import autotune_configs

# Backward-pass autotune config space. Forward kernels deliberately do not
# autotune (see ``l2norm_fwd_kernel`` for the rationale); only the bwd
# kernels still use this list because the bwd path is autograd-only and
# its dispatch overhead is not on a critical inference loop.
BT_LIST = [8, 16, 32, 64, 128]
NUM_WARPS_AUTOTUNE = [1, 2, 4, 8, 16] if IS_AMD else [1, 2, 4, 8, 16, 32]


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
    """L2 normalize per row, D > 512 (one row per program; no autotune --
    the kernel is too simple to benefit from config sweep, and the host
    dispatch overhead matters here).

    ``STORE_RSTD`` is a compile-time flag: when False the rstd store is
    dead-code-eliminated and the caller may pass any placeholder tensor
    as ``Rstd``.
    """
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


@triton.autotune(
    configs=autotune_configs(
        "GATED_DELTA_RULE",
        [triton.Config({}, num_warps=num_warps) for num_warps in NUM_WARPS_AUTOTUNE],
    ),
    key=["D"],
    **autotune_cache_kwargs,
)
@triton.jit
def l2norm_bwd_kernel1(
    y,
    rstd,
    dy,
    dx,
    eps,
    stride_y,
    stride_dy,
    D,
    BD: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    y += i_t * stride_y
    dx += i_t * D
    dy += i_t * stride_dy

    cols = tl.arange(0, BD)
    mask = cols < D
    b_y = tl.load(y + cols, mask=mask, other=0.0).to(tl.float32)
    b_rstd = tl.load(rstd + i_t).to(tl.float32)
    b_dy = tl.load(dy + cols, mask=mask, other=0.0).to(tl.float32)
    b_dx = b_dy * b_rstd - tl.sum(b_dy * b_y) * b_y * b_rstd
    tl.store(dx + cols, b_dx, mask=mask)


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
    """L2 normalize per row, D <= 512 (``BT`` rows per program).

    Uses direct pointer arithmetic instead of ``tl.make_block_ptr`` because
    on small kernels the block_ptr codegen prologue adds non-trivial
    overhead. ``STORE_RSTD`` is a
    compile-time flag: when False the rstd store is DCE-eliminated and
    the caller may pass any tensor as the ``Rstd`` argument.

    ``BT`` and ``num_warps`` are fixed at the call site (defaults
    ``_L2NORM_FWD_BT=32`` / ``_L2NORM_FWD_NUM_WARPS=4``) rather than
    autotuned: the autotune dispatch + per-NB specialization overhead
    outweighs any tile-size gains for this small kernel.
    """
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


@triton.autotune(
    configs=autotune_configs(
        "GATED_DELTA_RULE",
        [
            triton.Config({"BT": BT}, num_warps=num_warps)
            for num_warps in [1, 2, 4, 8, 16]
            for BT in BT_LIST
        ],
    ),
    key=["D", "NB"],
    **autotune_cache_kwargs,
)
@triton.jit
def l2norm_bwd_kernel(
    y,
    rstd,
    dy,
    dx,
    eps,
    stride_y,
    stride_dy,
    T: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    NB: tl.constexpr,
    BT: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)

    _p_y_0 = (i_t * BT) + tl.arange(0, BT)
    _p_y_1 = (0) + tl.arange(0, BD)
    b_y = tl.load(
        y + _p_y_0[:, None] * (stride_y) + _p_y_1[None, :] * (1),
        mask=(_p_y_0[:, None] < (T)) & (_p_y_1[None, :] < (D)),
        other=0.0,
    ).to(tl.float32)
    _p_rstd_0 = (i_t * BT) + tl.arange(0, BT)
    b_rstd = tl.load(rstd + _p_rstd_0 * (1), mask=(_p_rstd_0 < (T)), other=0.0).to(
        tl.float32
    )
    _p_dy_0 = (i_t * BT) + tl.arange(0, BT)
    _p_dy_1 = (0) + tl.arange(0, BD)
    b_dy = tl.load(
        dy + _p_dy_0[:, None] * (stride_dy) + _p_dy_1[None, :] * (1),
        mask=(_p_dy_0[:, None] < (T)) & (_p_dy_1[None, :] < (D)),
        other=0.0,
    ).to(tl.float32)
    b_dx = (
        b_dy * b_rstd[:, None] - tl.sum(b_dy * b_y, 1)[:, None] * b_y * b_rstd[:, None]
    )
    _p_dx_0 = (i_t * BT) + tl.arange(0, BT)
    _p_dx_1 = (0) + tl.arange(0, BD)
    tl.store(
        dx + _p_dx_0[:, None] * (D) + _p_dx_1[None, :] * (1),
        b_dx.to(dx.dtype.element_ty),
        mask=(_p_dx_0[:, None] < (T)) & (_p_dx_1[None, :] < (D)),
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
        need_rstd: If ``True``, also allocate and return the per-row
            reciprocal-std tensor required by ``l2norm_bwd`` for the
            autograd backward path. If ``False`` (default), both the
            rstd allocation and the in-kernel rstd write are skipped.
            ``L2NormFunction.forward`` passes
            ``need_rstd=True`` so autograd users get the correct
            behavior automatically; pure forward inference call sites
            should keep the default.

    Returns:
        ``(y, rstd)`` where ``rstd`` is the per-row reciprocal std when
        ``need_rstd=True`` and ``None`` otherwise.

    .. note::
        The default value of ``need_rstd`` is ``False``. Code that
        previously consumed ``rstd`` directly via ``y, rstd =
        l2norm_fwd(x)`` must now opt in with ``need_rstd=True``, or use
        the higher-level ``l2norm`` / ``L2NormFunction.apply`` wrappers
        which already pass the right flag.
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
        # Placeholder pointer. ``STORE_RSTD=False`` makes the kernel
        # never dereference it, so reusing ``y`` avoids even a 1-elem
        # allocation. (Any in-bounds tensor would work; ``y`` is handy.)
        rstd = y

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


def l2norm_bwd(
    y: torch.Tensor,
    rstd: torch.Tensor,
    dy: torch.Tensor,
    eps: float = 1e-6,
):
    """
    Backward pass for L2 normalization.

    Args:
        y (torch.Tensor): Normalized output from forward pass. y and dy
            must have stride 1 on the last dim.
        rstd (torch.Tensor): Reciprocal of standard deviation from forward pass.
        dy (torch.Tensor): Gradient w.r.t. output.
        eps (float): Small epsilon for numerical stability. Default: 1e-6.

    Returns:
        torch.Tensor: Gradient w.r.t. input, same shape as y.
    """
    y_shape_og = y.shape
    # The kernels take the row strides of y and dy, so strided views need no copy.
    y = y.reshape(-1, dy.shape[-1])
    dy = dy.reshape(-1, dy.shape[-1])
    assert dy.shape == y.shape
    assert (
        y.stride(-1) == 1 and dy.stride(-1) == 1
    ), "l2norm_bwd expects a unit stride on the last dim"
    T, D = y.shape[0], y.shape[-1]
    # allocate output
    dx = torch.empty((T, D), dtype=y.dtype, device=y.device)
    # Less than 64KB per feature: enqueue fused kernel
    MAX_FUSED_SIZE = 65536 // y.element_size()
    BD = min(MAX_FUSED_SIZE, triton.next_power_of_2(D))
    if D > BD:
        raise RuntimeError("This layer norm doesn't support feature dim >= 64KB.")

    if D <= 512:
        NB = triton.cdiv(T, 2048)

        def grid(meta):
            return (triton.cdiv(T, meta["BT"]),)

        l2norm_bwd_kernel[grid](
            y=y,
            rstd=rstd,
            dy=dy,
            dx=dx,
            eps=eps,
            stride_y=y.stride(0),
            stride_dy=dy.stride(0),
            T=T,
            D=D,
            BD=BD,
            NB=NB,
        )
    else:
        l2norm_bwd_kernel1[(T,)](
            y=y,
            rstd=rstd,
            dy=dy,
            dx=dx,
            eps=eps,
            stride_y=y.stride(0),
            stride_dy=dy.stride(0),
            D=D,
            BD=BD,
        )

    return dx.view(y_shape_og)


class L2NormFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    def forward(
        ctx,
        x,
        eps=1e-6,
        output_dtype=None,
    ):
        y, rstd = l2norm_fwd(x, eps, output_dtype, need_rstd=True)
        ctx.eps = eps
        ctx.x_dtype = x.dtype
        ctx.save_for_backward(y, rstd)
        return y

    @staticmethod
    @input_guard
    def backward(ctx, dy):
        y, rstd = ctx.saved_tensors
        dx = l2norm_bwd(y, rstd, dy, ctx.eps)
        return dx, None, None


def l2norm(
    x: torch.Tensor,
    eps: float = 1e-6,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """
    Apply L2 normalization to input tensor.

    Args:
        x (torch.Tensor): Input tensor of shape [..., D].
        eps (float): Small epsilon for numerical stability. Default: 1e-6.
        output_dtype (torch.dtype, optional): Output dtype. If None, uses input dtype.

    Returns:
        torch.Tensor: L2 normalized tensor of same shape as x.
    """
    return L2NormFunction.apply(x, eps, output_dtype)


l2_norm = l2norm


class L2Norm(nn.Module):
    """
    L2 Normalization module.

    Args:
        eps (float): Small epsilon for numerical stability. Default: 1e-6.
        output_dtype (torch.dtype, optional): Output dtype. If None, uses input dtype.
    """

    def __init__(
        self,
        eps: float = 1e-6,
        output_dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.eps = eps
        self.output_dtype = output_dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return l2norm(x, self.eps, self.output_dtype)
