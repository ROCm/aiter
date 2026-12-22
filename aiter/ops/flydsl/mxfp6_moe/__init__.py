# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL MXFP6 MoE (gfx950): the op (op), its launch wrappers (kernels), the host
policy that picks its kernels (policy) and the MX quantization of its operands (quant).
The kernels themselves are in aiter.ops.flydsl.kernels.moe.fused_moe.mxfp6_moe."""

from .op import (
    SUPPORTED_GFX,
    Mxfp6MoeWeights,
    flydsl_mxfp6_moe,
    prepare_mxfp6_moe_packed_weights,
    prepare_mxfp6_moe_weights,
)
from .policy import Mxfp6MoeConfig, Mxfp6StageConfig

__all__ = [
    "SUPPORTED_GFX",
    "Mxfp6MoeConfig",
    "Mxfp6MoeWeights",
    "Mxfp6StageConfig",
    "flydsl_mxfp6_moe",
    "prepare_mxfp6_moe_packed_weights",
    "prepare_mxfp6_moe_weights",
]
