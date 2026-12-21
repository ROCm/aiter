# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MoE weight preparation using PyTorch quantization."""

from aiter import QuantType, dtypes
from aiter.ops.quant import pertoken_quant


def quantize_moe_weight(weight, quant_type, quant_dtype):
    """Return quantized weights with one scale per expert or per row."""
    source = (
        weight.view(weight.shape[0], -1)
        if quant_type == QuantType.per_Tensor
        else weight
    )
    quantized, scale = pertoken_quant(source, quant_dtype=quant_dtype)
    return quantized.view(weight.shape), scale


def quantize_blockscale_weight(w):
    e, n, k = w.shape
    blocks = w.view(e, n // 128, 128, k // 128, 128).permute(0, 1, 3, 2, 4).contiguous()
    q, scale = pertoken_quant(blocks.view(e, -1, 128 * 128), quant_dtype=dtypes.fp8)
    q = (
        q.view(e, n // 128, k // 128, 128, 128)
        .permute(0, 1, 3, 2, 4)
        .contiguous()
        .view_as(w)
    )
    return q, scale.view(e, n // 128, k // 128)
