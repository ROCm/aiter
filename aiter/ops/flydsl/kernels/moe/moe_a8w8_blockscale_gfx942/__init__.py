# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx942 FP8 block-scale MoE GateUp / Down FlyDSL kernels (BM256 with an in-kernel BM128 pipeline).

The whole-MoE entry point that sorts, quantizes and launches them is
aiter.ops.flydsl.moe.fused_moe_fp8_blockscale_gfx942.
"""
