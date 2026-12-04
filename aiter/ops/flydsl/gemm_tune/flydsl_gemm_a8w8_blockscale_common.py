# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tune space for the gfx950 8-wave FP8 blockscale GEMM.

The tile, half-M pipeline, raw DMA, PID swizzle and permlane epilogue are fixed.
The preshuffle bit distinguishes the two weight layouts: ID 0 is plain B and
ID 1 is preshuffled B. Kernel names omit the fixed pipeline and DMA flags.
The historical B16 names also serve FP16 calls; the output tensor specializes
the epilogue, with separate runtime/AOT cache entries for the two dtypes.
No FlyDSL compiler imports are needed to read this table.
"""

from dataclasses import dataclass

TILE_M = 256
TILE_N = 256
TILE_K = 128
KERNEL_PREFIX = "flydsl_blockscale_8w_"
# The kernel's workgroup swizzle assumes 8 XCDs of 32 CUs; it is validated only
# on the 256-CU MI350X/MI355X, not on smaller gfx950 parts such as MI350P.
VALIDATED_CU_NUM = 256


@dataclass(frozen=True)
class kernelInstance:
    preshuffle_b: bool

    @property
    def name(self) -> str:
        return (
            f"{KERNEL_PREFIX}{TILE_M}x{TILE_N}x{TILE_K}_F8_F8_B16_"
            f"ps{int(self.preshuffle_b)}"
        )


# Candidate IDs are consecutive; --preshuffle selects the B layout.
kernels_list = {
    0: kernelInstance(False),
    1: kernelInstance(True),
}
kernels_by_name = {ki.name: ki for ki in kernels_list.values()}


def lds_bytes(K: int) -> int:
    # Eight padded 128x128 FP8 buffers and two 512-f32 A-scale buffers.
    # ScaleB uses scalar global loads; LDS no longer grows with K.
    return 8 * 16896 + 2 * 512 * 4


def kernel_fits_shape(
    ki: kernelInstance, M: int, N: int, K: int, gfx: str, cu_num: int
) -> bool:
    if gfx != "gfx950" or cu_num != VALIDATED_CU_NUM:
        return False
    if M <= 0 or N <= 0 or K < 256 or K % 256:
        return False
    if N % (16 if ki.preshuffle_b else 8):
        return False
    if lds_bytes(K) > 160 * 1024:
        return False
    # A/B/C bases are rebased in i64 per WG. Only local descriptor-relative
    # spans must fit signed i32, including the two speculative K prefetches.
    padded_m = (M + TILE_M - 1) // TILE_M * TILE_M
    padded_n = (N + TILE_N - 1) // TILE_N * TILE_N
    # Scale bases were not rebased. Keep their full extents/prefetch offsets
    # and the launch-grid arithmetic in range; do not restore a matrix-size cap.
    kb = K // 128
    if (
        max(
            TILE_M * K,
            TILE_N * K,
            TILE_M * N * 2,
            kb * padded_m * 4,
            (padded_n // 128) * kb * 4,
        )
        >= 2**31
    ):
        return False
    from ..kernels.blockscale_8wave.plan import plan_fits, plan_gemm

    plan = plan_gemm(M, N, K, ki.preshuffle_b)
    return plan_fits(plan, M, N, K, ki.preshuffle_b)
