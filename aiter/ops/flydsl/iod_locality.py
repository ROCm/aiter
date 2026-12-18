# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Capability interface for optional IOD-local MoE weight placement.

This branch's grouped GEMM and MegaMoE kernels read the standard shuffled
weights and scales. They do not implement the IOD-placed reader ABI, so callers
must keep those tensors in their original layout even on gfx1250.
"""


def mode() -> int:
    """Return zero until both MoE stages support the placed-weight reader ABI."""
    return 0


def place_w13(weight, scale, experts_cnt=None) -> bool:
    """Keep GEMM1's standard shuffled weight and scale untouched."""
    return False


def place_w2(weight, scale, experts_cnt=None) -> bool:
    """Keep GEMM2's standard shuffled weight and scale untouched."""
    return False
