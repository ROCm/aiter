# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""large_M: GEMM tasks of 256-row blocks with A and W staged through LDS, in the mega
kernel of ``mega.py``; ``host.ExtendRuntime`` runs it."""
