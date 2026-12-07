# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import math

from .enum import QuantType

# FP8 quant types whose non-split CK 2-stage stage1 clamps SiLU at a runtime limit.
RUNTIME_SILU_LIMIT_QUANT_TYPES = (
    QuantType.per_1x128,
    QuantType.per_Token,
    QuantType.per_Tensor,
)


def normalize_swiglu_limit(limit):
    """CK SiLU override: None/0/+inf disable; positive finite values clamp.

    Gate is upper-clamped and up is symmetrically clamped before SiLU.
    """
    if limit is None:
        return None
    limit = float(limit)
    if math.isnan(limit) or limit < 0:
        raise ValueError("swiglu_limit must be non-negative and not NaN")
    return None if limit == 0 or math.isinf(limit) else limit


def gfx942_row_keeps_row_count(
    kernel_name, quant_type, swiglu, routes, experts, replaced_tuned_row
) -> bool:
    """Whether a tuned ``impl__flydsl_gfx942__<config>`` row keeps a call that
    passes ``num_local_tokens``. The row was tuned at its token count, and the
    count of live rows is a device value dispatch cannot read. The batch-1,
    direct and 16-row decoding kernels do work per live route. A sorted 32-row
    or 64-row tile pads every expert to its block, so with few live rows it
    can do more work than the 32-row CK / ASM kernels the call runs otherwise:

    - per-tensor FP8 and int8: kept, the CK / ASM path cannot run this call
      at all;
    - BF16: kept where the alternative is the untuned CK default
      (``replaced_tuned_row`` false); against the tuned CK row it replaced,
      kept from 256 routes per expert at the row's token count, where the
      tile is ahead down to a quarter of the rows;
    - per-token FP8: kept for SwiGLU, whose alternative is the untuned CK
      default; not for the other activations, where the 1-stage ASM default
      is ahead below about half of the rows at any token count.

    Read from the name, so dispatch asks without importing the backend.
    """
    config = kernel_name.rpartition("__")[2].split(":", 1)[0].split("_")
    if len(config) < 4 or config[3] != "True":
        return True
    if quant_type == QuantType.per_Tensor:
        return True
    if quant_type == QuantType.No:
        return not replaced_tuned_row or routes >= 256 * experts
    return quant_type == QuantType.per_Token and swiglu
