# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Load MORI's ABI-matched Q4 implementation before its Python extension."""

import ctypes
import os
import sys

_cco_owner = None


def preload_sdma_cco():
    """Load an ABI-matched Q4 build before MORI's Python extension."""
    global _cco_owner
    if _cco_owner is not None:
        return True
    arch = os.environ.get("MORI_GPU_ARCHS", os.environ.get("FLYDSL_GPU_ARCH", ""))
    if (
        sys.platform != "linux"
        or "gfx1250" not in arch
        or os.environ.get("UNIQ_PRIVATE_CCO")
    ):
        return False
    if "mori.cco.cco" in sys.modules:
        # Do not replace an already initialized CCO implementation or context.
        return False
    from ._uniq_native.build_sdma_cco import build_sdma_cco

    path = build_sdma_cco()
    if path is None:
        return False
    _cco_owner = ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
    return True
