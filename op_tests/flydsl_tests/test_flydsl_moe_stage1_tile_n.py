# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""CPU tests for the FlyDSL stage-1 gate/up N-tile resolver.

The interleaved gate/up kernel walks ``2 * (inter_dim - inter_dim_pad)`` on its
N axis (one workgroup writes ``tile_n // 2`` output columns); separated gate/up
walks ``inter_dim``.  A tile that does not divide the walked axis over-reads N.
"""

import pytest

from aiter.ops.flydsl.moe_kernels import (
    FlydslStage1XcdGrid,
    resolve_flydsl_stage1_tile_n,
)


@pytest.mark.parametrize("inter_dim", [640, 1152])
def test_interleaved_axis_is_the_unpadded_gate_up_axis(inter_dim):
    assert resolve_flydsl_stage1_tile_n(inter_dim, 256, interleaved=True) == 256
    # Separated gate/up keeps the historical inter_dim check.
    assert resolve_flydsl_stage1_tile_n(inter_dim, 256) == 128


def test_interleaved_tile_falls_back_to_a_divisor_of_the_axis():
    assert resolve_flydsl_stage1_tile_n(576, 256, interleaved=True) == 128
    assert resolve_flydsl_stage1_tile_n(96, 256, interleaved=True) == 64
    # 640 - 64 = 576 real columns: the kernel walks 1152, not 1280.
    assert (
        resolve_flydsl_stage1_tile_n(640, 256, interleaved=True, inter_dim_pad=64)
        == 128
    )


def test_interleaved_wide_tile_needs_k_wave_one():
    # The k_wave > 1 LDS reduction path is only exercised with the 128 tile.
    assert resolve_flydsl_stage1_tile_n(1152, 256, interleaved=True, k_wave=2) == 128


def test_xcd_guard_keeps_the_stock_tile():
    # M=8, E=8, topk=1, block_m=16, N=640, persist_m=2, xcd_swizzle=4: the 256
    # tile launches 5x4 workgroups and the remap runs ids 0..15; ids 16..19 are
    # the last N tile of M blocks 0..3.
    grid = FlydslStage1XcdGrid(swizzle=4, grid_y=8, persist_m=2, reach=1, tile2_pad=0)
    assert (
        resolve_flydsl_stage1_tile_n(640, 256, interleaved=True, xcd_grid=grid) == 128
    )
    assert (
        resolve_flydsl_stage1_tile_n(
            640, 256, interleaved=True, xcd_grid=grid._replace(persist_m=1)
        )
        == 256
    )


def test_xcd_guard_never_widens_a_downgrade():
    # 576 walks 1152, so 128 is the legal tile; the stock 256 must not come
    # back even when a caller xcd_swizzle pads the launch (aiter#8512).
    grid = FlydslStage1XcdGrid(swizzle=4, grid_y=4, persist_m=1, reach=3, tile2_pad=64)
    assert (
        resolve_flydsl_stage1_tile_n(576, 256, interleaved=True, xcd_grid=grid) == 128
    )


def test_xcd_guard_keeps_the_stock_tile_when_the_launcher_pads_n():
    # The launcher appends a pad tile the in-kernel remap does not count, so
    # the 256 upgrade is not certified.
    grid = FlydslStage1XcdGrid(swizzle=4, grid_y=8, persist_m=1, reach=1, tile2_pad=128)
    assert (
        resolve_flydsl_stage1_tile_n(1152, 256, interleaved=True, xcd_grid=grid) == 128
    )
