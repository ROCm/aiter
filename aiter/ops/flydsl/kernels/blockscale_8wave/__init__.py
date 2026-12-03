# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx950 8-wave FP8 blockscale GEMM: the host-side planner (``plan``) and the
256x256 tile kernel (``tile``). The aiter adapter is
``aiter.ops.flydsl.gemm_a8w8_blockscale``."""
