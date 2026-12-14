# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx950 8-wave FP8 blockscale GEMM: the host-side planner (``plan``, whose
docstring tables the variants and why each runs where it does), the tile
kernel's compile-time variant of a plan (``variant``), the tile kernel
(``tile``: 256x256, 256x128 and short tiles, live rows, split-K and mixed
grids) and the M <= 16 kernel (``skinny``). The aiter adapter is
``aiter.ops.flydsl.gemm_a8w8_blockscale``."""
