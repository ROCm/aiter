# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import triton
import triton.language as tl


@triton.jit
def scale_to_fp16_range(x, AXIS: tl.constexpr):
    """``x`` scaled so that it cannot overflow an fp16 cast, and the exponent ``e``.
    The Triton twin of the Gluon helper in ``_gluon_kernels/common/utils.py``.

    Each slice along AXIS is divided by 2^e, the smallest power of two with
    max |x| <= 2^15 (``e`` holds one value per slice, reduced over AXIS); multiply
    the product back by 2^e. Slices with max |x| <= 2^15 get e = 0 and stay
    bit-exact. In a scaled slice, values under 2^-40 to 2^-39 of the slice max,
    depending on the max, flush to zero."""
    e = tl.maximum(tl.ceil(tl.log2(tl.max(tl.abs(x), axis=AXIS))) - 15.0, 0.0)
    return x * tl.exp2(-tl.expand_dims(e, AXIS)), e
