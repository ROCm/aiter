# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
from torch import Tensor

from ..jit.core import compile_ops
from ..jit.utils.chip_info import get_gfx_runtime as get_gfx
from ..utility import dtypes

__all__ = [
    "FUSED_QUANT_GEMV_KS",
    "gemm_a8w8_bpreshuffle_fused_quant",
    "gemm_a8w8_bpreshuffle_fused_quant_supported",
]

# K values the kernel is instantiated for: four waves split K in 64-wide loads.
FUSED_QUANT_GEMV_KS = frozenset(
    (512, 768, 1024, 1280, 1536, 2048, 2560, 3072, 3584, 4096, 5120, 6144, 7168, 8192)
)


@compile_ops(
    "module_gemm_a8w8_bpreshuffle_fused_quant",
    fc_name="gemm_a8w8_bpreshuffle_fused_quant",
    develop=True,
)
def _gemm_a8w8_bpreshuffle_fused_quant(
    out: Tensor,
    x: Tensor,
    weight: Tensor,
    w_scale: Tensor,
    x_q: Tensor | None = None,
    x_scale: Tensor | None = None,
) -> None: ...


def gemm_a8w8_bpreshuffle_fused_quant_supported(x: Tensor, weight: Tensor) -> bool:
    """Whether :func:`gemm_a8w8_bpreshuffle_fused_quant` can take ``x`` and
    ``weight``: gfx942, one contiguous 16-byte aligned bf16 row, an fp8
    ``[N, K]`` weight with ``N % 16 == 0`` and ``K`` in ``FUSED_QUANT_GEMV_KS``.
    Lets a caller choose the path once per shape instead of per call."""
    return (
        x.dtype == dtypes.bf16
        and x.dim() == 2
        and x.shape[0] == 1
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
        and weight.dtype == dtypes.fp8
        and weight.dim() == 2
        and weight.is_contiguous()
        and weight.shape[1] == x.shape[1]
        and weight.shape[0] % 16 == 0
        and x.shape[1] in FUSED_QUANT_GEMV_KS
        and get_gfx() == "gfx942"
    )


def gemm_a8w8_bpreshuffle_fused_quant(
    x: Tensor,
    weight: Tensor,
    w_scale: Tensor,
    out: Tensor | None = None,
    x_q: Tensor | None = None,
    x_scale: Tensor | None = None,
) -> Tensor:
    """One token through a per-token / per-channel FP8 projection, quant included.

    ``x`` is a ``[1, K]`` bf16 row, ``weight`` an fp8 ``[N, K]`` weight in
    ``shuffle_weight(w, layout=(16, 16))`` layout and ``w_scale`` its fp32
    per-channel scale (``N`` values). Returns ``[1, N]`` bf16 (into ``out`` when
    given), the result of

        x_q, x_scale = per_token_quant_hip(x, quant_dtype=dtypes.fp8)
        gemm_a8w8_bpreshuffle(x_q, weight, x_scale, w_scale, dtype=dtypes.bf16)

    in one launch. ``x_q`` and ``x_scale`` are bit for bit those of
    ``dynamic_per_token_scaled_quant`` for finite inputs; pass ``x_q``
    (``[1, K]`` fp8) and ``x_scale`` (one fp32) to receive them. The dot products
    accumulate in a different order than the GEMM, so the output may differ from
    it in the last bf16 bit.

    gfx942 only; check :func:`gemm_a8w8_bpreshuffle_fused_quant_supported` first.
    """
    if out is None:
        out = torch.empty((1, weight.shape[0]), dtype=dtypes.bf16, device=x.device)
    _gemm_a8w8_bpreshuffle_fused_quant(out, x, weight, w_scale, x_q, x_scale)
    return out
