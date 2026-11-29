# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Block-FP8 (128x128 weight scale) MoE layer for decode steps, gfx950."""

from .blockscale import (
    MAX_TOKENS,
    compile_decode_stage1,
    compile_decode_stage2,
    compile_moe_blockscale,
)

__all__ = [
    "MAX_TOKENS",
    "compile_decode_stage1",
    "compile_decode_stage2",
    "compile_moe_blockscale",
]
