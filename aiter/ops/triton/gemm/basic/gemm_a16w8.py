# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
import triton

from aiter.ops.triton._triton_kernels.common.splitk_reduce import (
    _gemm_splitk_reduce_kernel,
)
from aiter.ops.triton._triton_kernels.gemm.basic.gemm_a16w8 import (
    _gemm_a16w8_kernel,
    _get_config,
)
from aiter.ops.triton.utils.gemm_config_utils import compute_splitk_params
from aiter.ops.triton.utils.logger import AiterTritonLogger

_LOGGER = AiterTritonLogger()

_SUPPORTED_X_DTYPES = (torch.bfloat16, torch.float16)


def gemm_a16w8(
    x: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    dtype: torch.dtype | None = torch.bfloat16,
    y: torch.Tensor | None = None,
    config: dict | None = None,
    skip_reduce: bool | None = False,
) -> torch.Tensor:
    """
    Computes weight-only 8-bit quantized matmul Y = X @ dequant(W)^T (+ bias)
    with BF16/FP16 activations and INT8 (or FP8) weights.

    Supports both per-channel and groupwise-K weight quantization:
    - Per-channel: ``w_scale`` has shape ``(N,)`` or ``(N, 1)``.
    - Groupwise-K: ``w_scale`` has shape ``(N, num_groups)`` where ``K % num_groups == 0``.

    Args:
        x (torch.Tensor): Input activation matrix with shape ``(M, K)`` in BF16 or FP16.
        w (torch.Tensor): Quantized weight matrix with shape ``(N, K)`` in INT8 (or FP8).
        w_scale (torch.Tensor): Weight scale tensor with shape ``(N,)``, ``(N, 1)``,
            or ``(N, num_groups)``.
        bias (Optional[torch.Tensor]): Optional bias vector with shape ``(N,)``.
        dtype (Optional[torch.dtype]): Output datatype (default ``torch.bfloat16``).
        y (Optional[torch.Tensor]): Pre-allocated output tensor with shape ``(M, N)``.
        config (Optional[dict]): Kernel tuning parameters (``BLOCK_SIZE_M``, ``BLOCK_SIZE_N``,
            ``BLOCK_SIZE_K``, ``GROUP_SIZE_M``, ``NUM_KSPLIT``, ``SPLITK_BLOCK_SIZE``, etc.).
        skip_reduce (Optional[bool]): Skip reduction of split-K partial results when
            ``NUM_KSPLIT > 1``. Returns shape ``(NUM_KSPLIT, M, N)`` in FP32.

    Returns:
        torch.Tensor: Output matrix with shape ``(M, N)`` (or ``(NUM_KSPLIT, M, N)``
        when ``skip_reduce=True`` and ``NUM_KSPLIT > 1``).
    """
    _LOGGER.info(
        "GEMM_A16W8: x=%s w=%s w_scale=%s",
        tuple(x.shape),
        tuple(w.shape),
        tuple(w_scale.shape),
    )

    assert x.ndim == 2 and w.ndim == 2, "x and w must be 2D tensors"
    assert (
        x.dtype in _SUPPORTED_X_DTYPES
    ), f"x.dtype must be one of {_SUPPORTED_X_DTYPES}, got {x.dtype}"
    assert (
        x.shape[1] == w.shape[1]
    ), f"Incompatible dimensions: x.shape={tuple(x.shape)}, w.shape={tuple(w.shape)}"

    M, K = x.shape
    N, _ = w.shape

    if w_scale.ndim == 1:
        assert (
            w_scale.shape[0] == N
        ), f"Per-channel w_scale must have shape ({N},), got {tuple(w_scale.shape)}"
        per_channel = True
        group_k = K
        w_scale_t = w_scale.unsqueeze(0)
    elif w_scale.ndim == 2:
        assert (
            w_scale.shape[0] == N
        ), f"w_scale.shape[0] must equal N={N}, got {tuple(w_scale.shape)}"
        num_groups = w_scale.shape[1]
        if num_groups == 1:
            per_channel = True
            group_k = K
        else:
            assert (
                K % num_groups == 0
            ), f"K={K} must be divisible by w_scale.shape[1]={num_groups}"
            per_channel = False
            group_k = K // num_groups
        w_scale_t = w_scale.T
    else:
        raise AssertionError(
            f"w_scale must be 1D (N,) or 2D (N, num_groups), got {tuple(w_scale.shape)}"
        )

    if bias is not None:
        assert (
            bias.ndim == 1 and bias.shape[0] == N
        ), f"bias must have shape ({N},), got {tuple(bias.shape)}"

    if y is not None:
        assert y.ndim == 2 and y.shape == (
            M,
            N,
        ), f"y must have shape ({M}, {N}), got {tuple(y.shape)}"
        assert (
            y.device == x.device
        ), f"y.device ({y.device}) must match x.device ({x.device})"

    if config is None:
        config, _ = _get_config(M, N, K)
    else:
        config = dict(config)

    compute_splitk_params(config, K)

    return_y_pp = config["NUM_KSPLIT"] > 1 and bool(skip_reduce)

    if M == 0:
        if return_y_pp:
            return torch.empty(
                (config["NUM_KSPLIT"], 0, N), dtype=torch.float32, device=x.device
            )
        if y is None:
            return torch.empty((0, N), dtype=dtype, device=x.device)
        return y

    if bias is not None:
        bias = bias.contiguous()

    w_t = w.T

    if config["NUM_KSPLIT"] > 1:
        y_pp = torch.empty(
            (config["NUM_KSPLIT"], M, N), dtype=torch.float32, device=x.device
        )
    else:
        y_pp = None

    if y is None and not return_y_pp:
        y = torch.empty((M, N), dtype=dtype, device=x.device)

    grid = lambda META: (
        (
            META["NUM_KSPLIT"]
            * triton.cdiv(M, META["BLOCK_SIZE_M"])
            * triton.cdiv(N, META["BLOCK_SIZE_N"])
        ),
    )

    _gemm_a16w8_kernel[grid](
        x,
        w_t,
        y if config["NUM_KSPLIT"] == 1 else y_pp,
        w_scale_t,
        bias,
        M,
        N,
        K,
        x.stride(0),
        x.stride(1),
        w_t.stride(0),
        w_t.stride(1),
        0 if config["NUM_KSPLIT"] == 1 else y_pp.stride(0),
        y.stride(0) if config["NUM_KSPLIT"] == 1 else y_pp.stride(1),
        y.stride(1) if config["NUM_KSPLIT"] == 1 else y_pp.stride(2),
        w_scale_t.stride(0),
        w_scale_t.stride(1),
        GROUP_K=group_k,
        PER_CHANNEL=per_channel,
        ADD_BIAS=bias is not None,
        SKIP_REDUCE=bool(skip_reduce),
        **config,
    )

    if return_y_pp:
        return y_pp

    if config["NUM_KSPLIT"] > 1:
        REDUCE_BLOCK_SIZE_M = 32
        REDUCE_BLOCK_SIZE_N = 32
        ACTUAL_KSPLIT = triton.cdiv(K, config["SPLITK_BLOCK_SIZE"])

        grid_reduce = (
            triton.cdiv(M, REDUCE_BLOCK_SIZE_M),
            triton.cdiv(N, REDUCE_BLOCK_SIZE_N),
        )
        _gemm_splitk_reduce_kernel[grid_reduce](
            y_pp,
            y,
            bias,
            M,
            N,
            y_pp.stride(0),
            y_pp.stride(1),
            y_pp.stride(2),
            y.stride(0),
            y.stride(1),
            REDUCE_BLOCK_SIZE_M,
            REDUCE_BLOCK_SIZE_N,
            ACTUAL_KSPLIT,
            triton.next_power_of_2(config["NUM_KSPLIT"]),
            ADD_BIAS=bias is not None,
            activation="",
            use_activation=False,
            KERNEL_NAME="_gemm_a16w8_reduce_kernel",
        )

    return y
