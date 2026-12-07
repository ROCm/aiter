# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tune space for the gfx950 FP8 blockscale GEMM.

Two kernels share it. The 8-wave kernel has one 256x256x128 tile; its half-M
pipeline, raw DMA, PID swizzle and permlane epilogue are fixed. The 1-wave
kernel (no LDS, one wave per workgroup) has a ``16 * rt x 16 * ni`` tile for
small and medium M. The preshuffle bit distinguishes the two weight layouts.
IDs 0 and 1 are the 8-wave kernel with plain and preshuffled B; the 1-wave
tiles follow. Kernel names omit the fixed pipeline flags.
The historical B16 names also serve FP16 calls; the output tensor specializes
the epilogue, with separate runtime/AOT cache entries for the two dtypes.
No FlyDSL compiler imports are needed to read this table.
"""

from dataclasses import dataclass

TILE_M = 256
TILE_N = 256
TILE_K = 128
KERNEL_PREFIX = "flydsl_blockscale_"
# (16-row tiles, 16-column tiles) of a 1-wave workgroup. Kernel ids follow this
# order, so a new tile goes last.
ONE_WAVE_TILES = ((1, 1), (1, 2), (1, 4), (2, 2), (2, 4), (4, 2), (4, 4), (1, 8))
# The 1-wave grid reads a B tile once per m-block and an A tile once per
# column block, so it is worth measuring only for few m-blocks (small M) or few
# column blocks (narrow N), or where the 8-wave tile cannot run.
ONE_WAVE_MAX_M = 2048
ONE_WAVE_MAX_COLUMN_BLOCKS = 4
# With plain B the 8-wave kernel reads ScaleA in the caller's row-major
# [M, K/128] layout up to this K: it keeps the workgroup's [256, K/128] scale
# block in LDS, which has room for it next to the A/B tiles up to K/128 = 26.
# Above it the launch path passes a [K/128, M] copy.
SCALE_A_ROW_MAJOR_MAX_K = 3328


@dataclass(frozen=True)
class kernelInstance:
    preshuffle_b: bool
    waves: int = 8
    rt: int = TILE_M // 16
    ni: int = TILE_N // 16

    @property
    def name(self) -> str:
        return (
            f"{KERNEL_PREFIX}{self.waves}w_{16 * self.rt}x{16 * self.ni}x{TILE_K}"
            f"_F8_F8_B16_ps{int(self.preshuffle_b)}"
        )


# Candidate IDs are consecutive; --preshuffle selects the B layout.
kernels_list = {
    0: kernelInstance(False),
    1: kernelInstance(True),
}
for _rt, _ni in ONE_WAVE_TILES:
    for _ps in (False, True):
        kernels_list[len(kernels_list)] = kernelInstance(_ps, 1, _rt, _ni)
kernels_by_name = {ki.name: ki for ki in kernels_list.values()}


def lds_bytes(K: int) -> int:
    # Eight padded 128x128 FP8 buffers and two 512-f32 A-scale buffers.
    # ScaleB uses scalar global loads; LDS no longer grows with K.
    return 8 * 16896 + 2 * 512 * 4


def scale_a_row_major(ki: kernelInstance, K: int) -> bool:
    """Whether the kernel of ``ki`` reads ScaleA as row-major [M, K/128]. The
    answer depends on the compile key (kernel, K) only. The 8-wave kernel runs
    on gfx950 only (``kernel_fits_shape``)."""
    if ki.waves == 1:
        return not ki.preshuffle_b
    return not ki.preshuffle_b and K <= SCALE_A_ROW_MAJOR_MAX_K


def one_wave_fits_shape(ki: kernelInstance, M: int, N: int, K: int, gfx: str) -> bool:
    if gfx != "gfx950" or M <= 0 or N <= 0 or K < 128 or K % 128:
        return False
    if N % (16 if ki.preshuffle_b else 4):
        return False
    # Byte offsets are i32 from each tensor's base, for rows rounded up to the
    # m-block and columns to the column tile.
    padded_m = M + 16 * ki.rt
    padded_n = N + 16 * ki.ni
    return max(padded_m * K, padded_n * K, padded_m * padded_n * 2) < 2**31


def kernel_fits_shape(ki: kernelInstance, M: int, N: int, K: int, gfx: str) -> bool:
    if ki.waves == 1:
        return one_wave_fits_shape(ki, M, N, K, gfx)
    if gfx != "gfx950" or M <= 0 or N <= 0 or K < 256 or K % 256:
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
    return (
        max(
            TILE_M * K,
            TILE_N * K,
            TILE_M * N * 2,
            kb * padded_m * 4,
            (padded_n // 128) * kb * 4,
        )
        < 2**31
    )


def kernel_is_candidate(ki: kernelInstance, M: int, N: int, K: int, gfx: str) -> bool:
    """The tune space of a shape: the tiles that fit it and are worth
    measuring. ``kernel_fits_shape`` alone says what a tuned row may name."""
    if not kernel_fits_shape(ki, M, N, K, gfx):
        return False
    if ki.waves != 1 or M <= ONE_WAVE_MAX_M:
        return True
    column_blocks = (N + 16 * ki.ni - 1) // (16 * ki.ni)
    if column_blocks <= ONE_WAVE_MAX_COLUMN_BLOCKS:
        return True
    return not kernel_fits_shape(kernelInstance(ki.preshuffle_b), M, N, K, gfx)
