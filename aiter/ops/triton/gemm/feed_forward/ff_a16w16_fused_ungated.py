# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import warnings

import torch
import triton

from aiter.ops.triton._triton_kernels.common.activation import _get_activation_from_str
from aiter.ops.triton._triton_kernels.gemm.feed_forward.ff_a16w16_fused_ungated import (
    _ff_a16w16_fused_ungated,
    _get_config,
)
from aiter.ops.triton.utils.logger import AiterTritonLogger

_LOGGER = AiterTritonLogger()


def _ff_fused_output(y, accumulate, one_program_n, shape, dtype, device):
    """Returns (y, atomic_y) for the fused FF kernels.

    With one program along N, each element of y gets one partial product, so
    the kernel can store it (atomic_y False) instead of adding it to y. That
    is not possible when the result must be added to a given y (accumulate).
    Otherwise the kernel adds to y, which is zero-filled first unless the
    caller gave it to be added to.
    """
    if y is not None and accumulate:
        return y, True
    if one_program_n:
        if y is None:
            y = torch.empty(shape, dtype=dtype, device=device)
        return y, False
    if y is None:
        return torch.zeros(shape, dtype=dtype, device=device), True
    return y.zero_(), True


def ff_a16w16_fused_ungated(
    x,
    w_up,
    w_down,
    dtype: float | None = torch.bfloat16,
    y: torch.Tensor | None = None,
    config: dict | None = None,
    activation: str | None = None,
    b_up: torch.Tensor | None = None,
    b_down: torch.Tensor | None = None,
    accumulate: bool = True,
):
    """
    Computes a full feed-forward operation with activation (e.g FF with Relu):
    Y = act(X @ w_up.T + b_up) @ w_down + b_down.

    Key parameters:
    - X: Matrix X with shape (M, K).
    - w_up: Up-projection W with shape (N, K).
    - w_down: Down-projection W with shape (N, K).
    - dtype: Optional parameter to specify bf16 or fp16 datatype. Default is bf16
    - Y: Output Matrix Y with shape (M, K).
    If this is none, then it's created by this API and returned as output.
    If it is given, accumulate selects what happens to it (see below).
    - activation: Optional activation function to apply.
    One of ("gelu", "gelu_tanh", "silu", "silu_exp2", "relu", None)
    - b_up: Optional contiguous bias of the up-projection, shape (N,), with the
    dtype and device of X. It is added in fp32 before the activation.
    - b_down: Optional contiguous bias of the down-projection, shape (K,), with
    the dtype and device of X. It is added in fp32 to the result.
    - accumulate: Only used when Y is given. True (the default, as before):
    the result is added to Y, so Y must hold zeros to get the result alone.
    False: Y is overwritten with the result.

    When BLOCK_SIZE_N of the config covers N (one program along N) and the
    result does not have to be added to a given Y, each program stores its
    rows of Y: there is no zero fill and the call is one launch. Otherwise
    the kernel adds partial results to Y with atomic adds; a Y that the call
    allocates, or that it overwrites, is zero-filled first.

    Returns:
    - Y: The output matrix with shape (M, K).
    """

    _LOGGER.info(
        "FF_A16W16_FUSED_UNGATED: x=%s w_up=%s w_down=%s",
        tuple(x.shape),
        tuple(w_up.shape),
        tuple(w_down.shape),
    )

    # Shape checks
    assert (
        x.shape[1] == w_up.shape[1] == w_down.shape[1]
    ), f"Incompatible matrix shapes: x:{x.shape}, w_up:{w_up.shape}, w_down:{w_down.shape}"
    assert (
        w_up.shape[0] == w_down.shape[0]
    ), f"Incompatible matrix shapes: w_up:{w_up.shape}, w_down:{w_down.shape}"

    N, K = w_up.shape
    M = x.shape[0]
    assert N > 0, f"w_up must have at least one row, got shape {tuple(w_up.shape)}"
    # The kernel reads each bias with unit stride, in the dtype of x.
    for name, b, size in (("b_up", b_up, N), ("b_down", b_down, K)):
        if b is None:
            continue
        assert b.shape == (size,), f"{name} must have shape ({size},), got {b.shape}"
        assert (
            b.dtype == x.dtype
        ), f"{name} must have the dtype of x ({x.dtype}), got {b.dtype}"
        assert (
            b.device == x.device
        ), f"{name} must be on the device of x ({x.device}), got {b.device}"
        assert b.is_contiguous(), f"{name} must be contiguous, got stride {b.stride()}"
    if M > 64:
        warnings.warn(
            "The fused FF kernel is slower than the unfused equivalent for large batch sizes (>64)."
        )

    w_up = w_up.T

    if config is None:
        config, _ = _get_config(M, N, K)

    # NUM_KSPLIT is part of the GEMM config schema but this fused kernel has no
    # selectable split-K; strip it (without mutating a caller-supplied dict) so
    # it is not forwarded as an unknown kernel argument.
    config = {k: v for k, v in config.items() if k != "NUM_KSPLIT"}

    y, atomic_y = _ff_fused_output(
        y,
        accumulate,
        triton.cdiv(N, config["BLOCK_SIZE_N"]) == 1,
        (M, K),
        dtype,
        x.device,
    )

    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),
    )
    _ff_a16w16_fused_ungated[grid](
        x,
        w_up,
        w_down,
        y,
        M,
        N,
        K,
        x.stride(0),
        x.stride(1),
        w_up.stride(0),
        w_up.stride(1),
        w_down.stride(0),
        w_down.stride(1),
        y.stride(0),
        y.stride(1),
        activation=_get_activation_from_str(activation) if activation else "",
        use_activation=activation is not None,
        b_up_ptr=b_up,
        b_down_ptr=b_down,
        HAS_BIAS_UP=b_up is not None,
        HAS_BIAS_DOWN=b_down is not None,
        ATOMIC_Y=atomic_y,
        **config,
    )

    return y
