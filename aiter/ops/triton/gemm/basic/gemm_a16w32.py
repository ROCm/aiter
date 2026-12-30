# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
import triton

from aiter.jit.utils.torch_guard import torch_compile_guard
from aiter.ops.triton._triton_kernels.common.splitk_reduce import (
    _gemm_splitk_reduce_kernel,
)
from aiter.ops.triton._triton_kernels.gemm.basic.gemm_a16w32 import (
    _gemm_a16w32_bf16x3_kernel,
    _gemm_a16w32_fma_kernel,
    _get_config,
)
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils.common_utils import deserialize_str, serialize_dict
from aiter.ops.triton.utils.device_info import get_num_xcds
from aiter.ops.triton.utils.fused_splitk import fused_splitk_workspace
from aiter.ops.triton.utils.gemm_config_utils import compute_splitk_params
from aiter.ops.triton.utils.logger import AiterTritonLogger

_LOGGER = AiterTritonLogger()


def split_bf16x3(weight: torch.Tensor) -> torch.Tensor:
    """
    Splits an fp32 weight into three bf16 terms whose fp32 sum is the weight.

    Three bf16 terms hold 24 mantissa bits, as fp32 does, so the sum is exact for
    0 and for 2**-110 <= |w| < 2**128 - 2**119 (about 3.396e38). Below 2**-110,
    the bits under 2**-133 (the smallest bf16 step) are lost. Call it once, when
    the weights load.

    Args:
        weight (torch.Tensor): FP32 matrix with shape (N, K).

    Returns:
        torch.Tensor: Contiguous BF16 tensor with shape (3, N, K), largest term first.

    Raises:
        ValueError: If the weight has inf or NaN values, or values that round to
            inf in bf16 (|w| >= 2**128 - 2**119).
    """
    assert weight.dtype == torch.float32 and weight.dim() == 2, "fp32 (N, K) weight"
    if not torch.isfinite(weight).all():
        raise ValueError("the weight has inf or NaN values")
    terms = []
    rest = weight.detach().clone()
    for _ in range(3):
        term = rest.to(torch.bfloat16)
        terms.append(term)
        rest -= term.to(torch.float32)
    if not torch.isfinite(terms[0]).all():
        raise ValueError("the weight has values that round to inf in bf16")
    return torch.stack(terms).contiguous()


def gemm_a16w32_fake_tensor(
    x: torch.Tensor,
    w: torch.Tensor,
    w_bf16x3: torch.Tensor | None = None,
    y: torch.Tensor | None = None,
    config: str | None = None,
) -> torch.Tensor:
    if y is None:
        return torch.empty(
            (x.shape[0], w.shape[0]), dtype=torch.float32, device=x.device
        )
    return y


def _gemm_fma(x, w, y, config):
    M, K = x.shape
    N = w.shape[0]
    grid = (triton.cdiv(M, config["BLOCK_SIZE_M"]) * N,)
    _gemm_a16w32_fma_kernel[grid](
        x,
        w,
        y,
        M,
        N,
        K,
        x.stride(0),
        x.stride(1),
        w.stride(0),
        w.stride(1),
        y.stride(0),
        y.stride(1),
        BLOCK_SIZE_M=config["BLOCK_SIZE_M"],
        BLOCK_SIZE_K=config["BLOCK_SIZE_K"],
        cache_modifier=config["cache_modifier"],
        num_warps=config["num_warps"],
        num_stages=config["num_stages"],
        waves_per_eu=config["waves_per_eu"],
    )


def _gemm_bf16x3(x, b, y, config):
    # b is the fp32 weight (N, K), which the kernel splits, or its terms (3, N, K).
    M, K = x.shape
    N = b.shape[-2]
    compute_splitk_params(config, K)
    block_m, block_n = config["BLOCK_SIZE_M"], config["BLOCK_SIZE_N"]
    splits = config["NUM_KSPLIT"]
    tiles = triton.cdiv(M, block_m) * triton.cdiv(N, block_n)
    workspace = None
    if splits > 1:
        workspace = fused_splitk_workspace(
            y, tiles, splits, block_m, block_n, any_xcd=True
        )
    if workspace is None:
        # Unfused: each split writes its partial, then the reduce kernel adds them.
        out = y
        if splits > 1:
            out = torch.empty((splits, M, N), dtype=torch.float32, device=x.device)
        grid, partials, counters, fused_splits = (tiles * splits,), None, None, 1
    else:
        grid, partials, counters = workspace
        out, fused_splits = y, splits
    _gemm_a16w32_bf16x3_kernel[grid](
        x,
        b,
        out,
        partials,
        counters,
        M,
        N,
        K,
        x.stride(0),
        x.stride(1),
        b.stride(0) if b.dim() == 3 else 0,
        b.stride(-2),
        b.stride(-1),
        out.stride(0) if out.dim() == 3 else 0,
        out.stride(-2),
        out.stride(-1),
        **config,
        FUSED_SPLITS=fused_splits,
        ANY_XCD=get_arch() != "gfx950",
        NUM_XCDS=get_num_xcds(),
    )
    if out is not y:
        _gemm_splitk_reduce_kernel[(triton.cdiv(M, block_m), triton.cdiv(N, block_n))](
            out,
            y,
            None,
            M,
            N,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            y.stride(0),
            y.stride(1),
            BLOCK_SIZE_M=block_m,
            BLOCK_SIZE_N=block_n,
            ACTUAL_KSPLIT=splits,
            MAX_KSPLIT=triton.next_power_of_2(splits),
            ADD_BIAS=False,
            activation=None,
            use_activation=False,
            KERNEL_NAME="_gemm_a16w32_reduce_kernel",
        )


@torch_compile_guard(gen_fake=gemm_a16w32_fake_tensor)
def gemm_a16w32_(
    x: torch.Tensor,
    w: torch.Tensor,
    w_bf16x3: torch.Tensor | None = None,
    y: torch.Tensor | None = None,
    config: str | None = None,
) -> torch.Tensor:
    """
    Computes Y = X @ W^T in fp32 for a bf16 X and an fp32 weight W.

    The config of each M bucket selects one of two kernels with ``kernel_type``:

    - ``"bandwidth_bound"`` (small M): fp32 FMA on W, one row of W in each
      program (``BLOCK_SIZE_N`` is 1). It reads 4 bytes for each weight value.
    - ``"compute_bound"``: bf16 MFMA on the three bf16 terms of W. With
      ``w_bf16x3``, the kernel reads the terms (6 bytes for each weight
      value). Without it, the kernel splits each W tile into the same terms
      (4 bytes for each value, but more ALU work). Each K step loads the X tile
      one time and adds the three dots into one fp32 accumulator. On gfx950
      and gfx1250 split-K is in the kernel: the last split of a tile adds the
      partials in split order. Else a reduce kernel adds them.

    Both kernels match an fp32 GEMM of X and W up to fp32 rounding. The result
    does not depend on the order in which workgroups finish, and it is the
    same with and without ``w_bf16x3``.

    Args:
        x (torch.Tensor): BF16 input with shape (M, K).
        w (torch.Tensor): FP32 weight with shape (N, K).
        w_bf16x3 (Optional[torch.Tensor]): BF16 terms of w with shape (3, N, K),
            from split_bf16x3(w). Optional. It uses 1.5 times the memory of w.
            The bf16x3 kernel reads it when you give it. Without it, the
            kernel is 3 to 33% slower at N=128, K=6144 on gfx950.
        y (Optional[torch.Tensor]): Pre-allocated FP32 output with shape (M, N).
        config (Optional[str]): Kernel tuning parameters (kernel_type, BLOCK_SIZE_M,
            BLOCK_SIZE_N, BLOCK_SIZE_K, GROUP_SIZE_M, NUM_KSPLIT, cache_modifier,
            num_warps, num_stages, waves_per_eu, matrix_instr_nonkdim).

    Returns:
        y (torch.Tensor): FP32 output with shape (M, N).

    Limits: configs exist for gfx950, gfx1250 and gfx1250-strict only. Split-K
    launches use counters of the current stream, and graphs captured on a stream can
    share its counters. So do not run one graph on two streams at the same time, or
    two graphs captured on one stream at the same time on different streams. With
    torch < 2.10, a first split-K call on a stream inside a graph capture uses the
    reduce kernel. Without w_bf16x3, the limits of split_bf16x3 apply to w in the
    bf16x3 kernel: |w| >= 2**128 - 2**119 gives inf or NaN, and bits under 2**-133
    are lost.
    """
    _LOGGER.info("GEMM_A16W32: x.shape=%s, w.shape=%s", tuple(x.shape), tuple(w.shape))
    assert x.dtype == torch.bfloat16 and x.dim() == 2, "bf16 (M, K) x"
    assert w.dtype == torch.float32 and w.dim() == 2, "fp32 (N, K) w"
    if w_bf16x3 is not None:
        assert w_bf16x3.dtype == torch.bfloat16, "bf16 w_bf16x3"
        assert w_bf16x3.shape == (3, *w.shape), "w_bf16x3 must be (3, N, K)"
    assert x.shape[1] == w.shape[1], "x and w must have the same K"

    M, K = x.shape
    N = w.shape[0]

    if config is None:
        config, _ = _get_config(M, N, K)
    else:
        config = deserialize_str(config)
    kernel_type = config.pop("kernel_type", "compute_bound")
    assert kernel_type in ("bandwidth_bound", "compute_bound"), kernel_type

    if y is None:
        y = torch.empty((M, N), dtype=torch.float32, device=x.device)
    assert y.dtype == torch.float32 and y.shape == (M, N), "fp32 (M, N) y"

    if kernel_type == "bandwidth_bound":
        _gemm_fma(x, w, y, config)
    else:
        # The given terms are faster to read than w is to split.
        _gemm_bf16x3(x, w if w_bf16x3 is None else w_bf16x3, y, config)
    return y


def gemm_a16w32(
    x: torch.Tensor,
    w: torch.Tensor,
    w_bf16x3: torch.Tensor | None = None,
    y: torch.Tensor | None = None,
    config: dict | None = None,
) -> torch.Tensor:
    """
    Computes Y = X @ W^T in fp32 for a bf16 X and an fp32 weight W.

    See ``gemm_a16w32_`` for the arguments. Here ``config`` is a dict. The
    wrapper serializes it, so that torch.compile can trace the op.
    """
    config_hashable = serialize_dict(config) if config else None
    return gemm_a16w32_(x, w, w_bf16x3, y, config_hashable)
