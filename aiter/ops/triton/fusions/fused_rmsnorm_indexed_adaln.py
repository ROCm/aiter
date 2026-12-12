# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.


import torch
import triton

from aiter.ops.triton._triton_kernels.fusions.fused_rmsnorm_indexed_adaln import (
    _fused_indexed_adaln_bwd_kernel,
    _fused_rmsnorm_indexed_adaln_kernel,
    _get_config,
)
from aiter.ops.triton.utils.logger import AiterTritonLogger

_LOGGER = AiterTritonLogger()


def _tiles(op, M, N):
    """BLOCK_M, BLOCK_N and launch options of one op, fitted to the shape."""
    config = _get_config(op)
    block_m = config.pop("BLOCK_M")
    # Fewer rows than one block: one row per program.
    block_m = block_m if M >= block_m else 1
    # A row that fits in BLOCK_N is loaded once; a wider row is walked in tiles
    # instead of padded to the next power of two.
    block_n = min(config.pop("BLOCK_N"), triton.next_power_of_2(N))
    return block_m, block_n, config


def _check_table(x, shift_or_scale, indices, name):
    M, N = x.shape
    assert (
        shift_or_scale.ndim == 2 and shift_or_scale.shape[1] == N
    ), f"{name} table must be [G, {N}], got {tuple(shift_or_scale.shape)}"
    assert N <= 1 or shift_or_scale.stride(1) == 1, f"{name} needs unit stride along N"
    assert indices.shape == (M,), f"indices must be [{M}], got {tuple(indices.shape)}"
    assert indices.is_contiguous(), "indices must be contiguous"


def _adaln_forward(
    x, weight, shift, scale, indices, eps, out, round_intermediate, is_layernorm
):
    assert x.ndim == 2, f"x must be 2-D, got {tuple(x.shape)}"
    M, N = x.shape
    if weight is not None:
        assert weight.shape == (N,), f"weight must be [{N}], got {tuple(weight.shape)}"
    assert shift.shape == scale.shape, "shift and scale must have the same shape"
    _check_table(x, shift, indices, "shift")
    _check_table(x, scale, indices, "scale")

    if out is None:
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
    else:
        assert (
            out.shape == x.shape and out.dtype == x.dtype
        ), f"out must be [{M}, {N}] {x.dtype}, got {tuple(out.shape)} {out.dtype}"
    if M == 0 or N == 0:
        return out

    op = "layernorm_fwd" if is_layernorm else "rmsnorm_fwd"
    BLOCK_M, BLOCK_N, config = _tiles(op, M, N)

    _fused_rmsnorm_indexed_adaln_kernel[(triton.cdiv(M, BLOCK_M),)](
        out,
        x,
        weight,
        shift,
        scale,
        indices,
        M,
        N,
        x.stride(0),
        out.stride(0),
        shift.stride(0),
        scale.stride(0),
        eps,
        ROUND_INTERMEDIATE=round_intermediate,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        IS_LAYERNORM=is_layernorm,
        HAS_WEIGHT=weight is not None,
        SINGLE_TILE=BLOCK_N >= N,
        **config,
    )
    return out


def _adaln_backward(
    grad_out, x, weight, scale, indices, eps, grad_x, need_scale_grad, is_layernorm
):
    assert x.ndim == 2, f"x must be 2-D, got {tuple(x.shape)}"
    M, N = x.shape
    assert (
        grad_out.shape == x.shape
    ), f"grad_out must be [{M}, {N}], got {tuple(grad_out.shape)}"
    if weight is not None:
        assert weight.shape == (N,), f"weight must be [{N}], got {tuple(weight.shape)}"
    _check_table(x, scale, indices, "scale")
    for name, t in (("x", x), ("grad_out", grad_out)):
        assert N <= 1 or t.stride(1) == 1, f"{name} needs unit stride along N"

    if grad_x is None:
        grad_x = torch.empty((M, N), dtype=x.dtype, device=x.device)
    else:
        assert grad_x.shape == x.shape, f"grad_x must be [{M}, {N}]"
        assert N <= 1 or grad_x.stride(1) == 1, "grad_x needs unit stride along N"
    grad_scale = None
    if need_scale_grad:
        grad_scale = torch.empty((M, N), dtype=torch.float32, device=x.device)
    if M == 0 or N == 0:
        return grad_x, grad_scale

    op = "layernorm_bwd" if is_layernorm else "rmsnorm_bwd"
    BLOCK_M, BLOCK_N, config = _tiles(op, M, N)

    _fused_indexed_adaln_bwd_kernel[(triton.cdiv(M, BLOCK_M),)](
        grad_x,
        grad_scale,
        grad_out,
        x,
        weight,
        scale,
        indices,
        M,
        N,
        x.stride(0),
        grad_out.stride(0),
        grad_x.stride(0),
        grad_scale.stride(0) if need_scale_grad else 0,
        scale.stride(0),
        eps,
        IS_LAYERNORM=is_layernorm,
        HAS_WEIGHT=weight is not None,
        NEED_DSCALE=need_scale_grad,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        SINGLE_TILE=BLOCK_N >= N,
        **config,
    )
    return grad_x, grad_scale


def fused_rmsnorm_indexed_adaln(
    x: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float = 1e-5,
    out: torch.Tensor | None = None,
    round_intermediate: bool = False,
) -> torch.Tensor:
    """RMSNorm followed by a table-indexed affine modulation, in one pass.

        out[m] = rmsnorm(x[m], weight) * (1 + scale[indices[m]]) + shift[indices[m]]

    This is the adaptive-layernorm (AdaLN) step of a diffusion transformer.
    Every token carries an index into a small table of modulation vectors --
    one row per (modality, timestep) combination -- so the affine parameters
    vary per token while the table stays tiny.

    Key parameters:
    - x: [M, N] activations, contiguous
    - weight: [N] RMSNorm gain
    - shift, scale: [G, N] modulation table, one row per index value
    - indices: [M] int32/int64, one table row per token
    - eps: RMSNorm epsilon
    - out: optional [M, N] destination; allocated when omitted
    - round_intermediate: round to the output dtype at the points an unfused
      implementation would store, trading accuracy for comparability with it

    Doing the norm and the modulation together is what makes this worth a
    kernel: separately, the activation is written and re-read between them, and
    ``scale``/``shift`` are materialised at [M, N] by the gather. Fused, x is
    read once and out written once, and the table is read straight from cache.

    Returns:
    - out: [M, N], same dtype as x
    """
    _LOGGER.info(
        "FUSED_RMSNORM_INDEXED_ADALN: x=%s table=%s idx=%s",
        tuple(x.shape),
        tuple(scale.shape),
        tuple(indices.shape),
    )
    assert x.ndim == 2, f"x must be 2-D, got {tuple(x.shape)}"
    assert weight is not None, "weight is required"
    assert x.is_contiguous(), "x must be contiguous"
    if out is not None:
        assert out.is_contiguous(), "out must be contiguous"
    return _adaln_forward(
        x, weight, shift, scale, indices, eps, out, round_intermediate, False
    )


def fused_layernorm_indexed_adaln(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float = 1e-6,
    weight: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    round_intermediate: bool = False,
) -> torch.Tensor:
    """LayerNorm followed by a table-indexed affine modulation, in one pass.

        out[m] = layernorm(x[m], weight) * (1 + scale[indices[m]]) + shift[indices[m]]

    This is the AdaLN step of a Wan-style diffusion transformer block, where
    the norm is a LayerNorm without affine weights. The statistics are in
    fp32, with the biased variance, as in ``torch.nn.LayerNorm``.

    Key parameters:
    - x: [M, N] activations; rows can have a stride, N needs unit stride
    - shift, scale: [G, N] modulation table, one row per index value. Rows can
      have a stride. For per-token modulation, pass the [M, N] tensor (for
      example a view of a [M, 6, N] chunk) and ``indices = arange(M)``.
    - indices: [M] int32/int64, one table row per token
    - eps: LayerNorm epsilon
    - weight: optional [N] LayerNorm gain; there is no bias
    - out: optional [M, N] destination with unit stride along N
    - round_intermediate: round to the output dtype after the norm and after
      the multiplication, as an unfused implementation stores them

    Returns:
    - out: [M, N], same dtype as x
    """
    _LOGGER.info(
        "FUSED_LAYERNORM_INDEXED_ADALN: x=%s table=%s idx=%s",
        tuple(x.shape),
        tuple(scale.shape),
        tuple(indices.shape),
    )
    assert x.ndim == 2, f"x must be 2-D, got {tuple(x.shape)}"
    assert x.shape[1] <= 1 or x.stride(1) == 1, "x needs unit stride along N"
    if out is not None:
        assert out.shape[1] <= 1 or out.stride(1) == 1, "out needs unit stride along N"
    return _adaln_forward(
        x, weight, shift, scale, indices, eps, out, round_intermediate, True
    )


def fused_rmsnorm_indexed_adaln_backward(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float = 1e-5,
    grad_x: torch.Tensor | None = None,
    need_scale_grad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Backward of ``fused_rmsnorm_indexed_adaln`` for x, and optionally scale.

    The kernel computes 1 / rms of each row again from x, so the forward does
    not need to save it. It does not compute the weight gradient, so use it
    when the weight is frozen.

    Key parameters:
    - grad_out: [M, N] gradient of out; N needs unit stride
    - x, weight, scale, indices, eps: the forward inputs
    - grad_x: optional [M, N] destination with unit stride along N
    - need_scale_grad: also return dy * rmsnorm(x, weight) for each row

    The gradient of the shift table is
    ``zeros(G, N).index_add_(0, indices, grad_out)``. The gradient of the
    scale table is the same reduction over the returned per-row gradient.

    Returns:
    - grad_x: [M, N], same dtype as x
    - grad_scale: [M, N] fp32 per-row scale gradient, or None
    """
    _LOGGER.info(
        "FUSED_RMSNORM_INDEXED_ADALN_BACKWARD: x=%s table=%s",
        tuple(x.shape),
        tuple(scale.shape),
    )
    assert weight is not None, "weight is required"
    return _adaln_backward(
        grad_out, x, weight, scale, indices, eps, grad_x, need_scale_grad, False
    )


def fused_layernorm_indexed_adaln_backward(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float = 1e-6,
    weight: torch.Tensor | None = None,
    grad_x: torch.Tensor | None = None,
    need_scale_grad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Backward of ``fused_layernorm_indexed_adaln`` for x, and optionally scale.

    The kernel computes the mean and 1 / std of each row again from x, so the
    forward does not need to save them. It does not compute the weight
    gradient, so use it when there is no weight or the weight is frozen.

    Key parameters:
    - grad_out: [M, N] gradient of out; N needs unit stride
    - x, scale, indices, eps, weight: the forward inputs
    - grad_x: optional [M, N] destination with unit stride along N
    - need_scale_grad: also return dy * layernorm(x, weight) for each row

    The gradient of the shift table is
    ``zeros(G, N).index_add_(0, indices, grad_out)``. The gradient of the
    scale table is the same reduction over the returned per-row gradient.

    Returns:
    - grad_x: [M, N], same dtype as x
    - grad_scale: [M, N] fp32 per-row scale gradient, or None
    """
    _LOGGER.info(
        "FUSED_LAYERNORM_INDEXED_ADALN_BACKWARD: x=%s table=%s",
        tuple(x.shape),
        tuple(scale.shape),
    )
    return _adaln_backward(
        grad_out, x, weight, scale, indices, eps, grad_x, need_scale_grad, True
    )
