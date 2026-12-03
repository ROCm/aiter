# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MegaMoEGfx942's large-input path (large_M): GEMM tasks of 256-row blocks with A and
W staged through LDS (a8w4's fd2 MXFP4 decoded to FP8 on the way in), in the mega
kernel of ``mega.py``; ``host.ExtendRuntime`` runs it.
"""
