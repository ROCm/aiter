# SPDX-License-Identifier: MIT

from functools import lru_cache

from .gfx1151 import Rdna3Mxfp4W4a16Config, select_config

TARGET_ARCH = "gfx1151"


@lru_cache(maxsize=256)
def select_mxfp4_w4a16_config(
    arch: str, m: int, n: int, k: int, cu_count: int
) -> Rdna3Mxfp4W4a16Config:
    """Dispatch only to a selector tuned for the requested GPU."""
    if arch != TARGET_ARCH:
        raise ValueError(f"MXFP4 W4A16 requires {TARGET_ARCH}, got {arch}")
    if min(m, n, k, cu_count) < 1:
        raise ValueError("M, N, K and the compute-unit count must be positive")
    assert k % 32 == 0, "MXFP4 requires K divisible by 32"

    return select_config(m, n, k, cu_count)
