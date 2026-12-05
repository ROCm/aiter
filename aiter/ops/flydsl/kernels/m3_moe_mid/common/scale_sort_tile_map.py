# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The LDS helpers and layout constants of amd-kernels' scale-sort kernel (``common/scale_sort_tile_map.py``) that
``sort_scales_all`` builds on: 192 e8m0 bytes per token row, 32-row swizzled tiles of 6144 B (the bytes of aiter's
``e8m0_shuffle`` of the gathered rows)."""

import flydsl.expr as fx
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr.typing import T

from .epilogue import _lds_ptr

SCN = 192  # H / 32 scale bytes per token row
LDS_STRIDE = SCN + 4  # +4B pad: kills the 32-bank aliasing of the xl/xl+16 reads
TILE_B = 32 * SCN  # 6144 B per swizzled tile


def _lds_u8(base, off):
    v = _llvm.LoadOp(
        _ir.IntegerType.get_signless(8), _lds_ptr(base + off), alignment=1
    ).result
    return fx.Int32(_llvm.ZExtOp(T.i32, v).result)


def _lds_store_dw(val, base, off):
    _llvm.StoreOp(fx.Int32(val).ir_value(), _lds_ptr(base + off), alignment=4)
