# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.


import torch
import triton

from aiter.ops.triton._triton_kernels.fusions.fused_layernorm_indexed_adaln import (
    _fused_layernorm_indexed_adaln_kernel,
)
from aiter.ops.triton.utils.logger import AiterTritonLogger

_LOGGER = AiterTritonLogger()


def fused_layernorm_indexed_adaln(
    x: torch.Tensor,
    shift: torch.Tensor | None,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float = 1e-5,
    out: torch.Tensor | None = None,
    round_intermediate: bool = False,
) -> torch.Tensor:
    """LayerNorm followed by a table-indexed affine modulation, in one pass.

        out[m] = layernorm(x[m]) * (1 + scale[indices[m]]) + shift[indices[m]]

    The LayerNorm counterpart of ``fused_rmsnorm_indexed_adaln``, for diffusion
    transformers whose AdaLN step normalises with a LayerNorm that has no affine
    of its own (``elementwise_affine=False``): the mean is removed and the
    biased variance used, as ``F.layer_norm`` does over the last dimension.

    Key parameters:
    - x: [M, N] activations, contiguous
    - shift: [G, N] modulation table, one row per index value, or None for a
      block that only scales (Qwen-Image-2.1)
    - scale: [G, N] modulation table, one row per index value
    - indices: [M] int32/int64, one table row per token
    - eps: LayerNorm epsilon
    - out: optional [M, N] destination; allocated when omitted
    - round_intermediate: round to the output dtype at the points an unfused
      implementation would store, trading accuracy for comparability with it

    Returns:
    - out: [M, N], same dtype as x
    """
    _LOGGER.info(
        "FUSED_LAYERNORM_INDEXED_ADALN: x=%s table=%s idx=%s shift=%s",
        tuple(x.shape),
        tuple(scale.shape),
        tuple(indices.shape),
        shift is not None,
    )

    assert x.ndim == 2, f"x must be 2-D, got {tuple(x.shape)}"
    M, N = x.shape
    assert (
        scale.ndim == 2 and scale.shape[1] == N
    ), f"modulation table must be [G, {N}], got {tuple(scale.shape)}"
    assert (
        shift is None or shift.shape == scale.shape
    ), "shift and scale must have the same shape"
    assert indices.shape == (M,), f"indices must be [{M}], got {tuple(indices.shape)}"
    assert x.is_contiguous(), "x must be contiguous"
    assert indices.is_contiguous(), "indices must be contiguous"

    if out is None:
        out = torch.empty_like(x)
    else:
        assert (
            out.shape == x.shape and out.dtype == x.dtype
        ), f"out must be [{M}, {N}] {x.dtype}, got {tuple(out.shape)} {out.dtype}"
        assert out.is_contiguous(), "out must be contiguous"

    # Measured on gfx942 at 16280 rows: one tile per row is fastest for these two widths.
    if N in (4096, 8192):
        BLOCK_M, BLOCK_N = 1, N
    else:
        BLOCK_M = 4 if M >= 4 else 1
        BLOCK_N = 1024 if N >= 1024 else triton.next_power_of_2(N)

    _fused_layernorm_indexed_adaln_kernel[(triton.cdiv(M, BLOCK_M),)](
        out,
        x,
        scale if shift is None else shift,  # not read without HAS_SHIFT
        scale,
        indices,
        M,
        N,
        x.stride(0),
        out.stride(0),
        0 if shift is None else shift.stride(0),
        scale.stride(0),
        eps,
        HAS_SHIFT=shift is not None,
        ROUND_INTERMEDIATE=round_intermediate,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        num_warps=4,
    )
    return out
