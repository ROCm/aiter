# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tune space for the gfx950 FP8 blockscale GEMM (kernels/blockscale_8wave).

One candidate per B layout: ID 0 is plain B and ID 1 preshuffled B. Neither
names a kernel variant: the planner (blockscale_8wave/plan.py) picks the tile,
pipeline and split-K degree per launch from (M, N, K), so a tuned row says
"FlyDSL for this shape" and the tuner times the planner's choice. The B16 in
the names is not the output type; the same rows serve BF16 and FP16 calls, and
the output tensor specializes the epilogue (separate runtime/AOT cache entries
for the two dtypes). No FlyDSL compiler imports are needed to read this table.
"""

from dataclasses import dataclass

TILE_M = 256
TILE_N = 256
TILE_K = 128
KERNEL_PREFIX = "flydsl_blockscale_8w_"
# The planner counts workgroups against rounds of 256 CUs, split-K holds one
# ticket per tile for at most 256 tiles, and the pid remap deals blocks over 8
# XCDs, so other CU counts (MI350P, partition modes) are rejected. Tuned and
# timed on MI355X; MI350X (same CUs, lower clock) runs the same plans untuned.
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


def kernel_fits_shape(
    ki: kernelInstance, M: int, N: int, K: int, gfx: str, cu_num: int
) -> bool:
    if gfx != "gfx950" or cu_num != VALIDATED_CU_NUM:
        return False
    if M <= 0 or N <= 0 or K < 256 or K % 256:
        return False
    if N % (16 if ki.preshuffle_b else 8):
        return False
    # A/B/C bases are rebased in i64 per WG, so only WG-local descriptor spans
    # (with the two speculative K prefetches) must fit signed i32. The ScaleA
    # and ScaleB descriptors and the grid arithmetic span whole matrices.
    padded_m = (M + TILE_M - 1) // TILE_M * TILE_M
    padded_n = (N + TILE_N - 1) // TILE_N * TILE_N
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
