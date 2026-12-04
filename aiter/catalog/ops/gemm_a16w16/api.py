# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""``aiter.tuned_gemm.gemm_a16w16``: dense ``A @ B.T + bias`` in ``otype``.

``A`` is ``[..., K]``, its leading dimensions the ``M`` rows; ``B`` is ``[N, K]``,
in the preshuffled layout ``shuffle_weight(B, (16, 16))`` writes when
``B.is_shuffled`` is set; ``bias`` is ``[N]``. ``otype`` None is ``A``'s dtype.
``scale_a`` and ``scale_b`` make it a scaled GEMM, ``(A @ B.T) * scale_a *
scale_b + bias``, which is how fp8 inputs are served. The result is
``[*A.shape[:-1], N]``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from aiter.catalog.registry import register_operation
from aiter.tuned_gemm import gemm_a16w16


@dataclass(frozen=True)
class GemmA16W16_Input:
    A: torch.Tensor
    B: torch.Tensor
    bias: torch.Tensor | None = None
    otype: torch.dtype | None = None
    scale_a: torch.Tensor | None = None
    scale_b: torch.Tensor | None = None
    scale_c: torch.Tensor | None = None


@dataclass(frozen=True)
class GemmA16W16_Shape:
    m: int
    n: int
    k: int
    dtype: str
    b_dtype: str
    otype: str
    bias: bool
    scaled: bool
    output_scaled: bool
    b_preshuffled: bool
    # Dispatch sends an A whose rows cannot be viewed as one [M, K] matrix to
    # F.linear rather than to a tuned backend.
    a_rows_flatten: bool


def b_is_preshuffled(B: torch.Tensor) -> bool:
    return getattr(B, "is_shuffled", False) is True


def input_to_shape(x: GemmA16W16_Input) -> GemmA16W16_Shape:
    if x.A.dim() < 2 or x.B.dim() != 2 or x.B.shape[1] != x.A.shape[-1]:
        raise ValueError(
            f"A must be [..., K] and B [N, K], got {tuple(x.A.shape)} and "
            f"{tuple(x.B.shape)}"
        )
    n, k = x.B.shape
    if x.bias is not None and tuple(x.bias.shape) != (n,):
        raise ValueError(f"bias must be ({n},), got {tuple(x.bias.shape)}")
    try:
        x.A.view(-1, k)
        a_rows_flatten = True
    except RuntimeError:
        a_rows_flatten = False

    return GemmA16W16_Shape(
        m=x.A.numel() // k,
        n=n,
        k=k,
        dtype=str(x.A.dtype),
        b_dtype=str(x.B.dtype),
        otype=str(x.otype or x.A.dtype),
        bias=x.bias is not None,
        scaled=x.scale_a is not None or x.scale_b is not None,
        output_scaled=x.scale_c is not None,
        b_preshuffled=b_is_preshuffled(x.B),
        a_rows_flatten=a_rows_flatten,
    )


def run_gemm_a16w16(x: GemmA16W16_Input) -> torch.Tensor:
    return gemm_a16w16(x.A, x.B, x.bias, x.otype, x.scale_a, x.scale_b, x.scale_c)


def unshuffled(B: torch.Tensor) -> torch.Tensor:
    """``B`` in row-major ``[N, K]``, undoing ``shuffle_weight(B, (16, 16))``.

    That layout stores each 16-row block of ``B`` as consecutive ``[16, 16 bytes]``
    tiles, K-major within the block.
    """
    if not b_is_preshuffled(B):
        return B
    layout = getattr(B, "aiter_shuffle_layout", (16, 16))
    if tuple(layout) != (16, 16) or getattr(B, "aiter_shuffle_is_guinterleave", False):
        raise ValueError(f"reference reads only the (16, 16) shuffle, not {layout}")
    n, k = B.shape
    vec = 16 // B.element_size()
    tiles = B.reshape(n // 16, k // (4 * vec), 4, 16, vec)
    return tiles.permute(0, 3, 1, 2, 4).reshape(n, k)


def gemm_a16w16_reference(x: GemmA16W16_Input) -> torch.Tensor:
    if x.scale_c is not None:
        # Backends disagree on it: torch ignores it, hipBLASLt scales the output.
        raise ValueError("the output scale scale_c has no single meaning to test")
    acc = x.A.float() @ unshuffled(x.B).float().T
    if x.scale_a is not None:
        acc = acc * x.scale_a.float()
    if x.scale_b is not None:
        acc = acc * x.scale_b.float()
    if x.bias is not None:
        acc = acc + x.bias.float()
    return acc.to(x.otype or x.A.dtype)


gemm_a16w16_op = register_operation(
    gemm_a16w16,
    run_gemm_a16w16,
    name="gemm_a16w16",
    input_type=GemmA16W16_Input,
    shape_type=GemmA16W16_Shape,
    input_to_shape=input_to_shape,
    reference=gemm_a16w16_reference,
)
