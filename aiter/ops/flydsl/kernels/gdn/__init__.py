# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL Gated DeltaNet (GDN / GDR) device kernels.

Host wrappers live in ``aiter/ops/flydsl/gdn_*.py`` and
``aiter/ops/flydsl/linear_attention*_kernels.py``. Import kernels from their
submodules: this package imports none of them, so using one does not load the rest.
"""
