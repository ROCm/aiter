# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""GEMM epilogue that stores its output as the next A4W4 GEMM's A operand.

A host GEMM epilogue holds each output row as 8 consecutive columns in each of 16 lanes
(lane ``l`` of a DPP row: columns ``8 l .. 8 l + 7`` of the wave's 128), so an MXFP4 group
of 32 columns is one lane quad. Each group takes its E8M0 scale from the quad's largest
magnitude, rounded up as AITER's MXFP4 quantize rounds it (``ceil_pow2(amax / 6)``,
``emit_mx_e8m0_scale``). Each lane converts its 8 values with ``v_cvt_scalef32_pk_fp4_f32``
and stores their 4 bytes in the row-major codes, and quad lane 0 stores the group's scale
byte in the shuffled layout (``mx_scale_shuffle_idx``, ``csrc/include/mx_quant_utils.h``).
Given the same BF16 values, the result is bit for bit ``get_hip_quant(QuantType.per_1x32)(
y, shuffle=True)``'s, so the next A4W4 GEMM reads it unchanged.

The scales of the rows the shuffled layout pads to 256, and of the columns it pads to 8,
are not written: no A4W4 GEMM reads them into its output, and the quantize leaves them
unset too.
"""

import flydsl.expr as fx
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels.mxfp6_a_store import QUAD_SWAP_1, QUAD_SWAP_2, _row_move
from aiter.ops.flydsl.kernels.quant_utils import emit_mx_e8m0_scale
from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_store, ptr_buf_tensor
from aiter.utility.mx_types import MX_DEFAULT_ROUND_MODE, MxDtypeInt

GROUP = 32  # values per MXFP4 group: one E8M0 scale
LANE_VALUES = 8  # a lane's columns of a row: one 4-byte word of codes
SCALE_TILE_COLS = (
    8  # the shuffled scales tile their columns 8 wide (one 256-wide K tile)
)
SCALE_TILE_ROWS = 256  # and pad their rows to 256
SCALE_BAND_ROWS = 32  # rows of one band of scale tiles
F32_EXPONENT_SHIFT = 23


def mxfp4_quad(values):
    """A lane's 8 FP32 values (BF16 ones, as the quantize takes them) of a 32-value group
    that its lane quad holds: ``(e8m0, word)``, the group's E8M0 scale byte (as Int32) and
    the lane's 8 FP4 codes, as AITER's MXFP4 quantize computes them. Every lane of the quad
    calls it."""
    v = [fx.Float32(x) for x in values]
    amax = fx.Float32(0.0)
    for x in v:
        amax = fx.max(amax, fx.max(x, -x))
    amax = fx.max(amax, _row_move(amax, QUAD_SWAP_1))
    amax = fx.max(amax, _row_move(amax, QUAD_SWAP_2))
    e8m0 = fx.Int32(
        emit_mx_e8m0_scale(amax, mode=MX_DEFAULT_ROUND_MODE, dtype=MxDtypeInt.FP4_E2M1)
    )
    # The dequant scale, a power of two, as the quantize hands it to the convert.
    scale = (e8m0 << F32_EXPONENT_SHIFT).bitcast(fx.Float32)
    word = fx.Int32(0)
    for p in range(LANE_VALUES // 2):
        word = fx.Int32(
            fx.rocdl.cvt_scalef32_pk_fp4_f32(
                T.i32, word, v[2 * p], v[2 * p + 1], scale, p
            )
        )
    return e8m0, word


def mx_scale_shuffle_index(scale_cols_pad, row, group):
    """The byte offset of ``row``'s scale of ``group`` in the shuffled layout:
    ``aiter::mx_scale_shuffle_idx``. Per 32-row band and 8-scale tile, 256 bytes as one
    dword per MFMA lane (row % 16, group % 4), byte (row % 32) // 16 + 2 ((group % 8) // 4).
    """
    return (
        (row // SCALE_BAND_ROWS) * (scale_cols_pad * SCALE_BAND_ROWS)
        + (group // SCALE_TILE_COLS) * 256
        + (group % 4) * 64
        + (row % 16) * 4
        + ((group % SCALE_TILE_COLS) // 4) * 2
        + (row % SCALE_BAND_ROWS) // 16
    )


class StoreAMxfp4:
    """Stores a ``c_rows`` x ``c_cols`` GEMM output as MXFP4 A (``K = c_cols``) at ``codes``
    (``[c_rows, c_cols / 2]`` bytes) and ``scales`` (``[pad256(c_rows), pad8(c_cols / 32)]``
    bytes), Int64 addresses. Each buffer must be at most 2 GiB: the offsets into them are
    Int32."""

    def __init__(self, codes, scales, c_rows, c_cols, lane_id):
        self.qpos = lane_id % 4
        self.c_rows = c_rows
        self.row_words = c_cols // LANE_VALUES
        scale_cols = c_cols // GROUP
        self.scale_cols_pad = (
            (scale_cols + (SCALE_TILE_COLS - 1)) // SCALE_TILE_COLS * SCALE_TILE_COLS
        )
        rows_pad = (
            (fx.Int64(c_rows) + (SCALE_TILE_ROWS - 1))
            // SCALE_TILE_ROWS
            * SCALE_TILE_ROWS
        )
        self.code_words = fx.Int64(c_rows) * fx.Int64(self.row_words)
        self.scale_bytes = rows_pad * fx.Int64(self.scale_cols_pad)
        self.words = ptr_buf_tensor(
            codes, fx.Int32, num_records_bytes=self.code_words * 4
        )
        self.bytes = ptr_buf_tensor(scales, fx.Int8, num_records_bytes=self.scale_bytes)

    def store_row(self, values, row, col):
        """``values``: this lane's 8 FP32 outputs (already rounded to BF16) of ``row`` at
        columns ``col .. col + 7``; every lane of the wave calls it."""
        e8m0, word = mxfp4_quad(values)
        valid = row < self.c_rows
        index = valid.select(
            row * self.row_words + col // LANE_VALUES, fx.Int32(self.code_words)
        )
        buf_copy_store(self.words, index, word, fx.Int32)
        s_index = mx_scale_shuffle_index(self.scale_cols_pad, row, col // GROUP)
        store = (self.qpos == 0) & valid
        s_index = store.select(s_index, fx.Int32(self.scale_bytes))
        buf_copy_store(self.bytes, s_index, fx.Int8(e8m0), fx.Int8)
