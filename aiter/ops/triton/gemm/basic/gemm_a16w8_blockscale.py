# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
import triton

from aiter.ops.triton._triton_kernels.common.splitk_reduce import (
    _gemm_splitk_reduce_kernel,
)
from aiter.ops.triton._triton_kernels.gemm.basic.gemm_a16w8_blockscale import (
    _gemm_a16w8_blockscale_kernel,
    _gemm_a16w8_blockscale_preshuffle_kernel,
    _get_config,
)
from aiter.ops.triton.utils.gemm_config_utils import compute_splitk_params
from aiter.ops.triton.utils.logger import AiterTritonLogger

_LOGGER = AiterTritonLogger()


def gemm_a16w8_blockscale(
    x: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    dtype: torch.dtype | None = torch.bfloat16,
    y: torch.Tensor | None = None,
    prequant: bool | None = False,
    config: dict | None = None,
    skip_reduce: bool | None = False,
    bias: torch.Tensor | None = None,
    group_k: int | None = None,
):
    """
    Computes the 8 bit matmul Y = X x WT (+ bias) using block-scale, groupwise-K,
    or per-channel weight quantization.

    Key parameters:
    - x: Matrix X with shape (M, K) in BF16 or FP16.
    - w: Matrix W with shape (N, K) in FP8 or INT8.
    - w_scale: Scale tensor for W with shape (N,) for per-channel or (scale_n, scale_k).
    - bias: Optional contiguous 1D bias vector with shape (N,) and stride(0) == 1.
    - group_k: Optional explicit K group size (for non-power-of-two groups such as 96).

    Returns:
    - Y: The output matrix with shape (M, N), or FP32 partials (NUM_KSPLIT, M, N)
      when skip_reduce=True and NUM_KSPLIT > 1.

    *scale_k = (K + scale_block_size_k - 1) // scale_block_size_k
    **scale_n = (N + scale_block_size_n - 1) // scale_block_size_n
    """
    _LOGGER.info(
        "GEMM_A16W8_BLOCKSCALE: x=%s w=%s w_scale=%s",
        tuple(x.shape),
        tuple(w.shape),
        tuple(w_scale.shape),
    )

    assert x.ndim == 2 and w.ndim == 2, "x and w must be 2D tensors"
    M, K = x.shape
    N, _ = w.shape

    # Check constraints.
    assert x.shape[1] == w.shape[1], "Incompatible dimensions!!!"

    if w_scale.ndim == 1:
        assert (
            w_scale.shape[0] == N
        ), f"Per-channel w_scale must have shape ({N},), got {tuple(w_scale.shape)}"
        w_scale_t = w_scale.unsqueeze(0)
        resolved_group_k = triton.next_power_of_2(K)
        group_n = 1
    elif w_scale.ndim == 2:
        w_scale_t = w_scale.T
        scale_k, scale_n = w_scale_t.shape
        if group_k is not None:
            assert group_k > 0 and scale_k == triton.cdiv(
                K, group_k
            ), f"group_k={group_k} does not match w_scale.shape[1]={scale_k} for K={K}"
        if group_k is not None and scale_k > 1:
            resolved_group_k = group_k
        else:
            resolved_group_k = triton.next_power_of_2(triton.cdiv(K, scale_k))
        group_n = 1 if scale_n == N else triton.next_power_of_2(triton.cdiv(N, scale_n))
    else:
        raise AssertionError(
            f"w_scale must be 1D (N,) or 2D (scale_n, scale_k), got {tuple(w_scale.shape)}"
        )

    if bias is not None:
        assert (
            bias.ndim == 1 and bias.shape[0] == N
        ), f"bias must have shape ({N},), got {tuple(bias.shape)}"
        assert bias.stride(0) == 1, "bias must be contiguous (stride(0) == 1)"

    if y is not None:
        assert y.ndim == 2 and y.shape == (
            M,
            N,
        ), f"y must have shape ({M}, {N}), got {tuple(y.shape)}"
        assert (
            y.device == x.device
        ), f"y.device ({y.device}) must match x.device ({x.device})"

    # Transpose w
    w = w.T

    if config is None:
        config, _ = _get_config(M, N, K)
    else:
        config = dict(config)

    # Shrink BLOCK_SIZE_K until one K tile holds a single scale group. Groups that
    # are not a multiple of 16 keep a per-element FP32 scale tile in the kernel;
    # BLOCK_SIZE_K <= 32 keeps that tile within shared memory on every arch.
    group_k_pow2 = resolved_group_k & -resolved_group_k
    config["BLOCK_SIZE_K"] = min(
        config["BLOCK_SIZE_K"], group_k_pow2 if group_k_pow2 >= 16 else 32
    )

    # Normalizing can lower NUM_KSPLIT, so size the outputs afterwards.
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

    if config["NUM_KSPLIT"] > 1:
        y_pp = torch.empty(
            (config["NUM_KSPLIT"], M, N), dtype=torch.float32, device=x.device
        )
    else:
        y_pp = None

    if y is None and not return_y_pp:
        y = torch.empty((M, N), dtype=dtype, device=x.device)

    # Scale block sizes
    config["GROUP_K"] = resolved_group_k
    config["GROUP_N"] = group_n

    DTYPE_MAX = (
        torch.finfo(w.dtype).max
        if torch.is_floating_point(w)
        else torch.iinfo(w.dtype).max
    )
    grid = lambda META: (
        (
            META["NUM_KSPLIT"]
            * triton.cdiv(M, META["BLOCK_SIZE_M"])
            * triton.cdiv(N, META["BLOCK_SIZE_N"])
        ),
    )
    _gemm_a16w8_blockscale_kernel[grid](
        x,
        w,
        y if config["NUM_KSPLIT"] == 1 else y_pp,
        w_scale_t,
        bias,
        M,
        N,
        K,
        x.stride(0),
        x.stride(1),
        w.stride(0),
        w.stride(1),
        0 if config["NUM_KSPLIT"] == 1 else y_pp.stride(0),
        y.stride(0) if config["NUM_KSPLIT"] == 1 else y_pp.stride(1),
        y.stride(1) if config["NUM_KSPLIT"] == 1 else y_pp.stride(2),
        w_scale_t.stride(0),
        w_scale_t.stride(1),
        PREQUANT=prequant,
        DTYPE_MAX=DTYPE_MAX,
        DTYPE_MIN=-DTYPE_MAX,
        ADD_BIAS=bias is not None,
        SKIP_REDUCE=bool(skip_reduce),
        **config,
    )

    if return_y_pp:
        return y_pp
    elif config["NUM_KSPLIT"] > 1:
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
            KERNEL_NAME="_gemm_a8w8_blockscale_reduce_kernel",
        )

    return y


def gemm_a16w8_blockscale_preshuffle(
    x: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    dtype: float | None = torch.bfloat16,
    y: torch.Tensor | None = None,
    prequant: bool | None = False,
    config: dict | None = None,
    skip_reduce: bool | None = False,
):
    """
    Computes the 8 bit matmul Y = X x WT using the block-scale quantization approach.

    Key parameters:
    - X: Matrix X with shape (M, K).
    - W: Matrix W with shape (N, K).
    - W_scale: Scale tensor for W with shape (**scale_n, *scale_k).

    Returns:
    - Y: The output matrix with shape (M, N).

    *scale_k = (K + scale_block_size_k - 1) // scale_block_size_k
    **scale_n = (N + scale_block_size_n - 1) // scale_block_size_n
    """
    _LOGGER.info(
        "GEMM_A16W8_BLOCKSCALE: x=%s w=%s w_scale=%s",
        tuple(x.shape),
        tuple(w.shape),
        tuple(w_scale.shape),
    )

    M, K = x.shape
    N, K = w.shape
    N = N * 16
    K = K // 16

    # Check constraints.
    assert x.shape[1] == w.shape[1] // 16, "Incompatible dimensions!!!"

    if config is None:
        config, _ = _get_config(M, N, K, True)

    # Normalizing can lower NUM_KSPLIT, so size the outputs afterwards.
    compute_splitk_params(config, K)

    return_y_pp = config["NUM_KSPLIT"] > 1 and skip_reduce

    if config["NUM_KSPLIT"] > 1:
        y_pp = torch.empty(
            (config["NUM_KSPLIT"], M, N), dtype=torch.float32, device=x.device
        )
    else:
        y_pp = None

    if y is None and not return_y_pp:
        y = torch.empty((M, N), dtype=dtype, device=x.device)

    # Scale block sizes
    # TODO: need a better way to pass scale block sizes around
    config["GROUP_K"] = triton.next_power_of_2(
        triton.cdiv(K, w_scale.shape[1])
    )  # scale_block_size_k
    config["GROUP_N"] = triton.next_power_of_2(
        triton.cdiv(N, w_scale.shape[0])
    )  # scale_block_size_n

    assert (
        config["GROUP_K"] == config["BLOCK_SIZE_K"]
    ), "GROUP_K must equal BLOCK_SIZE_K"

    DTYPE_MAX = (
        torch.finfo(w.dtype).max
        if torch.is_floating_point(w)
        else torch.iinfo(w.dtype).max
    )
    # grid = (config["NUM_KSPLIT"], triton.cdiv(M, config["BLOCK_SIZE_M"]) * triton.cdiv(N, config["BLOCK_SIZE_N"]),)
    grid = lambda META: (
        (
            META["NUM_KSPLIT"]
            * triton.cdiv(M, META["BLOCK_SIZE_M"])
            * triton.cdiv(N, META["BLOCK_SIZE_N"])
        ),
    )
    _gemm_a16w8_blockscale_preshuffle_kernel[grid](
        x,
        w,
        y if config["NUM_KSPLIT"] == 1 else y_pp,
        w_scale,
        M,
        N,
        K,
        x.stride(0),
        x.stride(1),
        w.stride(0),
        w.stride(1),
        0 if config["NUM_KSPLIT"] == 1 else y_pp.stride(0),
        y.stride(0) if config["NUM_KSPLIT"] == 1 else y_pp.stride(1),
        y.stride(1) if config["NUM_KSPLIT"] == 1 else y_pp.stride(2),
        w_scale.stride(0),
        w_scale.stride(1),
        PREQUANT=prequant,
        DTYPE_MAX=DTYPE_MAX,
        DTYPE_MIN=-DTYPE_MAX,
        **config,
    )

    if return_y_pp:
        return y_pp
    elif config["NUM_KSPLIT"] > 1:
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
            None,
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
            ADD_BIAS=False,
            activation="",
            use_activation=False,
            KERNEL_NAME="_gemm_a8w8_blockscale_reduce_kernel",
        )

    return y
