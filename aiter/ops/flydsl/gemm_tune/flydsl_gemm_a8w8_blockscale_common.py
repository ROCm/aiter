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
# LDS of a gfx950 workgroup, and one padded 128x128 FP8 A or B tile in it.
LDS_BYTES = 160 * 1024
AB_SLOT_BYTES = 16896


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


def ab_lds_slots(tile_m: int, tile_n: int) -> int:
    """A/B tiles the 8-wave kernel keeps in LDS: a ping-pong pair of each
    128-row A half and 128-column B half (the 192-row tile's bottom A half is
    64 rows, half a slot), or a ring of four A and four B tiles for the
    128x128 tile."""
    if tile_n == TILE_N and tile_m != TILE_M:
        return 6 if tile_m == 128 else 7
    return 8


def scale_a_block(K: int, tile_m: int) -> tuple[int, int]:
    """(row stride, size), in dwords, of the LDS block that holds a
    workgroup's row-major [tile_m, K/128] ScaleA. A wave reads 16 rows' scales
    per LDS read; a row stride of 2 * odd dwords puts them in 16 different
    banks. The block is filled by whole 512-dword loads (one dword per lane),
    so it is rounded up to them."""
    stride = K // 128
    if stride % 4 == 0:
        stride += 2
    return stride, (tile_m * stride + 511) // 512 * 512


def scale_a_block_fits(K: int, tile_m: int, tile_n: int) -> bool:
    """Whether the ScaleA block fits a workgroup's LDS next to its A/B tiles."""
    return (
        ab_lds_slots(tile_m, tile_n) * AB_SLOT_BYTES + scale_a_block(K, tile_m)[1] * 4
        <= LDS_BYTES
    )


def scale_a_window() -> tuple[int, int, int]:
    """(K tiles, row stride, size), the last two in dwords, of one of the two
    LDS windows in which the 128x128 tile keeps a workgroup's row-major
    ScaleA when the whole block does not fit: [128 rows, K tiles of the
    window], the largest pair that fits next to the A/B slots. The stride
    follows the bank rule of scale_a_block. While the K loop reads one window
    it refills the other with 512-dword loads (one dword per lane) that each
    start at a row, the last one at the row that makes it end with the tile's
    last row: two loads per loop iteration of four K tiles. The window is a
    power of two K tiles: the K loop turns a K tile into (window, column)
    with a shift and a mask (a division there measured 7 % slower)."""
    budget = (LDS_BYTES - ab_lds_slots(128, 128) * AB_SLOT_BYTES) // 4
    best = None
    for tiles in (4, 8, 16, 32, 64):
        stride = tiles + 2
        rows = 512 // stride
        size = (128 - rows) * stride + 512
        loads = -(-(128 - rows) // rows) + 1
        if rows < 128 and 2 * size <= budget and loads <= tiles // 2:
            best = tiles, stride, size
    return best


def _scale_a_block_max_k(tile_m: int, tile_n: int) -> int:
    # The block grows with K, so the largest K that fits bounds every K of the
    # kernel (a multiple of 256).
    K = 256
    while scale_a_block_fits(K + 256, tile_m, tile_n):
        K += 256
    return K


# With plain B the 8-wave kernel reads ScaleA in the caller's row-major
# [M, K/128] layout while the workgroup's [tile rows, K/128] scale block fits
# LDS next to the tile's A/B slots; this is the largest such K of each tile
# (256x256: 3328, 192x256: 7424, 128x256: 15104, 128x128: 6912). Above it the
# 128x128 tile keeps two windows of the block in LDS (scale_a_window) and the
# launch path passes the other tiles a [K/128, M] copy.
SCALE_A_ROW_MAJOR_MAX_K = {
    tile: _scale_a_block_max_k(*tile)
    for tile in ((TILE_M, TILE_N), (192, TILE_N), (128, TILE_N), (128, 128))
}


def scale_a_row_major(
    ki: kernelInstance, K: int, tile_m: int = TILE_M, tile_n: int = TILE_N
) -> bool:
    """Whether the kernel of ``ki`` reads ScaleA as row-major [M, K/128]. The
    answer depends on the compile key (kernel, K, 8-wave tile) only. The
    8-wave kernel runs on gfx950 only (``kernel_fits_shape``)."""
    if ki.waves == 1:
        return not ki.preshuffle_b
    return not ki.preshuffle_b and (
        K <= SCALE_A_ROW_MAJOR_MAX_K[tile_m, tile_n] or (tile_m, tile_n) == (128, 128)
    )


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
    if lds_bytes(K) > LDS_BYTES:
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
