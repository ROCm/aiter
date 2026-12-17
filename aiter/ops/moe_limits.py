# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import math

from .enum import ActivationType, QuantType

# FP8 quant types whose non-split CK 2-stage stage1 clamps SiLU at a runtime limit.
RUNTIME_SILU_LIMIT_QUANT_TYPES = (
    QuantType.per_1x128,
    QuantType.per_Token,
    QuantType.per_Tensor,
)


def normalize_swiglu_limit(limit):
    """A SiLU `swiglu_limit`: None, 0 and +inf do not clamp (None); a positive finite
    value clamps at itself. Gate is upper-clamped and up is symmetrically clamped
    before SiLU. A Swiglu limit reads otherwise: `activation_clamp`.
    """
    if limit is None:
        return None
    limit = float(limit)
    if math.isnan(limit) or limit < 0:
        raise ValueError("swiglu_limit must be non-negative and not NaN")
    return None if limit == 0 or math.isinf(limit) else limit


def require_swiglustep_limit(limit: float | None) -> float:
    """Step clamps after SiLU; unlike the CK override, it has no disabled limit."""
    if (
        not isinstance(limit, (int, float))
        or isinstance(limit, bool)
        or not math.isfinite(limit)
        or limit <= 0
    ):
        raise ValueError(
            f"SwigluStep requires a positive finite swiglu_limit, got {limit!r}"
        )
    return float(limit)


# The clamp of a Swiglu call that sets no limit (None or 0).
SWIGLU_DEFAULT_LIMIT = 7.0


def activation_clamp(activation, swiglu_limit, g1u1=True):
    """The value at which `activation` clamps for a caller's `swiglu_limit`, or None
    for no clamp. This is the `swiglu_limit` contract of `fused_moe`:

    - SiLU: a positive finite limit clamps (gate from above, up on both sides, before
      the SiLU); None, 0 and inf do not clamp.
    - Swiglu: None and 0 mean its default clamp, `SWIGLU_DEFAULT_LIMIT` (7.0); inf does
      not clamp; a positive finite limit clamps at that value.
    - Any other activation, and a g1u0 (ungated) call, has no clamp: the limit is
      ignored.

    A negative or NaN limit raises ValueError for SiLU and Swiglu.
    """
    if activation not in (ActivationType.Silu, ActivationType.Swiglu):
        return None
    if swiglu_limit is not None:
        value = float(swiglu_limit)
        if math.isnan(value) or value < 0:
            raise ValueError("swiglu_limit must be non-negative and not NaN")
    if not g1u1:
        return None
    if activation == ActivationType.Swiglu:
        if not swiglu_limit:
            return SWIGLU_DEFAULT_LIMIT
        return None if math.isinf(value) else value
    return normalize_swiglu_limit(swiglu_limit)


def kernel_swiglu_limit(activation, swiglu_limit, g1u1=True):
    """The `swiglu_limit` to hand a kernel for `activation_clamp`: the clamp; for a
    Swiglu without one, inf (kernels read None and 0 as 7.0 there); else None."""
    clamp = activation_clamp(activation, swiglu_limit, g1u1)
    if clamp is None and activation == ActivationType.Swiglu:
        return math.inf
    return clamp


def caller_swiglu_limit(activation, clamp):
    """A caller's `swiglu_limit` that `activation_clamp` reads as `clamp`: for a Swiglu,
    None for 7.0 and inf for no clamp; else `clamp`."""
    if activation != ActivationType.Swiglu:
        return clamp
    if clamp is None:
        return math.inf
    return None if clamp == SWIGLU_DEFAULT_LIMIT else clamp
