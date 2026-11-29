# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Register the FlyDSL block-FP8 decode backend with ``fused_moe``."""

from aiter.fused_moe_registry import register_fused_moe_impl

register_fused_moe_impl(
    "flydsl_bsdecode", "aiter.ops.flydsl.moe_blockscale_decode:run_moe_bs_decode_impl"
)
