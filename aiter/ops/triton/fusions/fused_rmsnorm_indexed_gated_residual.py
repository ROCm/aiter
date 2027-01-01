# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
import triton

from aiter.ops.triton._triton_kernels.fusions.fused_rmsnorm_indexed_adaln import (
    _fused_rmsnorm_indexed_adaln_kernel,
)
from aiter.ops.triton.utils.config_utils import load_config_json, resolve_config_dir
from aiter.ops.triton.utils.logger import AiterTritonLogger

_LOGGER = AiterTritonLogger()


def _get_config() -> dict:
    config_dir = resolve_config_dir("fusions", "FUSED_RMSNORM_INDEXED_GATED_RESIDUAL")
    return dict(load_config_json(f"{config_dir}/DEFAULT.json", required=True)["any"])


def fused_rmsnorm_indexed_gated_residual(
    residual: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    gate: torch.Tensor,
    indices: torch.Tensor,
    eps: float = 1e-5,
    out: torch.Tensor | None = None,
    round_intermediate: bool = False,
) -> torch.Tensor:
    """RMSNorm, table-indexed gating, and residual add in one pass.

        out[m] = residual[m] + gate[indices[m]] * rmsnorm(x[m], weight)

    This closes an attention or MLP branch in an adaptive diffusion transformer.
    Every token carries an index into a small gate table, with one row per
    modality/timestep combination.

    Key parameters:
    - residual, x: [M, N] activations with unit stride along N
    - weight: [N] RMSNorm gain
    - gate: [G, N] gate table
    - indices: [M] int32/int64, one table row per token
    - eps: RMSNorm epsilon
    - out: optional [M, N] destination; may be ``residual``
    - round_intermediate: round the norm and gated product at the points an eager
      implementation stores them, trading accuracy for comparability

    Returns ``out`` with the same shape and dtype as ``residual``.
    """
    _LOGGER.info(
        "FUSED_RMSNORM_INDEXED_GATED_RESIDUAL: residual=%s table=%s idx=%s",
        tuple(residual.shape),
        tuple(gate.shape),
        tuple(indices.shape),
    )

    assert residual.ndim == 2, f"residual must be 2-D, got {tuple(residual.shape)}"
    assert residual.dtype in (
        torch.bfloat16,
        torch.float16,
        torch.float32,
    ), f"unsupported dtype: {residual.dtype}"
    M, N = residual.shape
    assert x.shape == residual.shape, f"x must be [{M}, {N}], got {tuple(x.shape)}"
    assert x.dtype == residual.dtype, "x and residual must have the same dtype"
    assert weight.shape == (N,), f"weight must be [{N}], got {tuple(weight.shape)}"
    assert (
        weight.dtype == residual.dtype
    ), "weight and residual must have the same dtype"
    assert gate.ndim == 2 and gate.shape[1] == N, f"gate table must be [G, {N}]"
    assert gate.dtype == residual.dtype, "gate and residual must have the same dtype"
    assert indices.shape == (M,), f"indices must be [{M}], got {tuple(indices.shape)}"
    assert indices.dtype in (torch.int32, torch.int64), "indices must be int32/int64"
    assert indices.is_contiguous(), "indices must be contiguous"

    if out is None:
        out = torch.empty_like(residual)
    else:
        assert out.shape == residual.shape, "out must match residual's shape"
        assert out.dtype == residual.dtype, "out must match residual's dtype"

    assert residual.is_cuda, "residual must be a CUDA tensor"
    for name, tensor in (
        ("x", x),
        ("weight", weight),
        ("gate", gate),
        ("indices", indices),
        ("out", out),
    ):
        assert tensor.device == residual.device, f"{name} must be on {residual.device}"
    assert weight.is_contiguous(), "weight must be contiguous"
    for name, tensor in (
        ("residual", residual),
        ("x", x),
        ("gate", gate),
        ("out", out),
    ):
        assert N <= 1 or tensor.stride(1) == 1, f"{name} must have unit stride along N"
    assert M <= 1 or N == 0 or out.stride(0) >= N, "out rows must not overlap"
    if M == 0 or N == 0:
        return out

    config = _get_config()
    block_n = min(config.pop("BLOCK_N"), triton.next_power_of_2(N))
    block_m = min(config.pop("BLOCK_M"), triton.next_power_of_2(M))
    _fused_rmsnorm_indexed_adaln_kernel[(triton.cdiv(M, block_m),)](
        out,
        x,
        weight,
        gate,
        gate,
        residual,
        gate,
        indices,
        M,
        N,
        x.stride(0),
        out.stride(0),
        0,
        0,
        residual.stride(0),
        gate.stride(0),
        eps,
        GATED_RESIDUAL=True,
        ROUND_INTERMEDIATE=round_intermediate,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        **config,
        enable_fp_fusion=False,
    )
    return out
