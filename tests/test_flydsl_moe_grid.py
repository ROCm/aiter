# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Exercise the FlyDSL MoE launch arithmetic with static values on the CPU."""

import itertools

import flydsl.expr as fx
import pytest

from aiter.ops.flydsl.kernels.mfma_preshuffle_pipeline import xcd_remap_grid
from aiter.ops.flydsl.kernels.mixed_moe_gemm_2stage_common import _stage1_grid_x
from aiter.ops.flydsl.moe_common import GateMode


@pytest.mark.parametrize("tile_n", [64, 128, 256])
@pytest.mark.parametrize("mode", list(GateMode))
def test_stage1_grid_x(tile_n, mode):
    # Each case gives the stored width, pad and columns consumed by GEMM2.
    for width, pad, consumed in (
        (640, 0, 640),
        (640, 64, 640),
        (640, 128, 512),
        (768, 192, 640),
        (768, 256, 512),
    ):
        if mode is GateMode.GATE_ONLY:
            consumed = width - pad
        single = mode in (GateMode.INTERLEAVE, GateMode.MOCK_GATE_ONLY)
        cols = tile_n // 2 if single else tile_n
        gx = _stage1_grid_x(2 * width, pad, tile_n, mode)
        assert (gx - 1) * cols < consumed <= gx * cols


@pytest.mark.parametrize("num_xcds", [4, 8])
@pytest.mark.parametrize("group", [1, 4, 8])
def test_xcd_grid_permutation(group, num_xcds):
    # Exercise every remainder modulo the XCD count, grids smaller than an XCD
    # group, and a partial final M group. Static FlyDSL scalars need no device.
    for m, n in itertools.product(range(1, 10), (1, 5, 9, 10, 20)):
        grid = set(itertools.product(range(m), range(n)))
        actual = set()
        for row, col in grid:
            i, j = xcd_remap_grid(
                fx.Int32(row),
                fx.Int32(col),
                fx.Int32(m),
                fx.Int32(n),
                fx.Int32(group),
                num_xcds,
            )
            actual.add((int(i), int(j)))
            if m * n % num_xcds == 0:
                # Preserve the established order on balanced grids.
                local, xcd = divmod(row * n + col, num_xcds)
                rank = xcd * (m * n // num_xcds) + local
                first = rank // (group * n) * group
                col_ref, row_offset = divmod(rank % (group * n), min(group, m - first))
                assert (int(i), int(j)) == (first + row_offset, col_ref)
        assert actual == grid, (m, n, group)
