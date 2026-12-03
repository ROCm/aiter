# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""GEMM epilogue that stores its output as the next A6W6 GEMM's A operand.

A host GEMM epilogue holds each output row as 8 consecutive columns in each of 16 lanes
(lane ``l`` of a DPP row: columns ``8 l .. 8 l + 7`` of the wave's 128). An MXFP6 group of
32 columns is therefore one lane quad, which is exactly the unit ``quant_mxfp6_gemm`` works
in (4 threads x 8 values): this module repeats its arithmetic on the registers. Each group
goes through the 32-wide Hadamard (in-lane butterflies, then the two quad swaps, then the
1 / sqrt(32) factor in BF16), takes its E8M0 scale from the quad's largest magnitude, and
is converted by ``v_cvt_scalef32_2xpk16_fp6_f32`` in quad lane 0, which stores the group's
24 bytes and scale byte in the ``mxfp6_c0c1_256_padk2`` layout. Given the same BF16 values,
the result is bit for bit ``quant_mxfp6_gemm``'s, so the next GEMM reads it unchanged.

Guard tiles and padding rows are not written: allocate the output zeroed, as
``quant_mxfp6_gemm`` does.
"""

import flydsl.expr as fx

from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from aiter.ops.flydsl.kernels.quant_utils import emit_f32_to_e2m3_native
from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_store, ptr_buf_tensor


def _row_move(value, ctrl):
    """value from another lane of the DPP row (ctrl). Every lane of the row has a source under the
    controls used here, so zero fill never shows; it lets LLVM fold the move into its consumer.
    """
    bits = fx.Float32(value).bitcast(fx.Int32)
    return fx.Int32(update_dpp_i32(bits, bits, ctrl, 0xF, 0xF, True)).bitcast(
        fx.Float32
    )


TILE_ROWS = 256
K_TILE = 128
GROUP = 32
PADK = 2
PACKED_TILE_BYTES = 24576
SCALE_TILE_BYTES = 1024
QUAD_SWAP_1 = 0xB1  # quad_perm [1, 0, 3, 2]
QUAD_SWAP_2 = 0x4E  # quad_perm [2, 3, 0, 1]
HADAMARD32_NORM = 0.1767578125  # 1 / sqrt(32) in BF16, as quant_mxfp6_gemm applies it
GELU_C = 0.7978845608028654  # sqrt(2 / pi)


def gelu_tanh(values):
    """GELU, tanh approximation (Wan's FFN), on FP32 values, as x * sigmoid(2u):
    0.5 x (1 + tanh(u)) = x / (1 + exp(-2u)), u = sqrt(2 / pi) (x + 0.044715 x^3). One exp2
    and one reciprocal per value (the sign-restored tanh takes more)."""
    from aiter.ops.flydsl.kernels.act import sigmoid_batch

    inner = [
        x * (fx.Float32(GELU_C) + fx.Float32(GELU_C * 0.044715) * x * x) for x in values
    ]
    s = sigmoid_batch(inner, alpha=2.0)
    return [x * s[i] for i, x in enumerate(values)]


class StoreAMxfp6:
    """Stores a ``c_rows`` x ``c_cols`` GEMM output as MXFP6 A (``K = c_cols``) at ``packed``
    and ``scales`` (Int64 addresses)."""

    def __init__(self, packed, scales, c_rows, c_cols, lane_id):
        self.lane_id = lane_id
        self.qpos = lane_id % 4
        # The quad stages of the Hadamard as one multiply-add each: peer + sign * x is x + peer in
        # the lane that keeps the sum and peer - x in its partner (exact: sign is +-1).
        self.sign1 = ((self.qpos % 2) == 1).select(fx.Float32(-1.0), fx.Float32(1.0))
        self.sign2 = (self.qpos >= 2).select(fx.Float32(-1.0), fx.Float32(1.0))
        self.c_rows = c_rows
        self.nk_pad = c_cols // K_TILE + PADK
        tiles = (
            (fx.Int64(c_rows) + (TILE_ROWS - 1)) // TILE_ROWS * fx.Int64(self.nk_pad)
        )
        self.packed_bytes = tiles * PACKED_TILE_BYTES
        self.scale_bytes = tiles * SCALE_TILE_BYTES
        self.words4 = ptr_buf_tensor(
            packed,
            fx.Int32,
            unit_elems=4,
            unit_stride=1,
            num_records_bytes=self.packed_bytes,
        )
        self.words2 = ptr_buf_tensor(
            packed,
            fx.Int32,
            unit_elems=2,
            unit_stride=1,
            num_records_bytes=self.packed_bytes,
        )
        self.bytes = ptr_buf_tensor(scales, fx.Int8, num_records_bytes=self.scale_bytes)

    def _hadamard32(self, values):
        v = list(values)
        for h in (1, 2, 4):
            out = list(v)
            for i0 in range(8):
                if i0 & h:
                    continue
                x0, x1 = v[i0], v[i0 + h]
                out[i0] = x0 + x1
                out[i0 + h] = x0 - x1
            v = out
        v = [_row_move(x, QUAD_SWAP_1) + self.sign1 * x for x in v]
        norm = fx.Float32(HADAMARD32_NORM)
        return [(_row_move(x, QUAD_SWAP_2) + self.sign2 * x) * norm for x in v]

    def store_row(self, values, row, col):
        """``values``: this lane's 8 FP32 outputs (already rounded to BF16) of ``row`` at
        columns ``col .. col + 7``; every lane of the wave calls it."""
        v = self._hadamard32([fx.Float32(x) for x in values])
        amax = fx.Float32(0.0)
        for x in v:
            amax = amax.maximumf(x.maximumf(-x))
        amax = amax.maximumf(_row_move(amax, QUAD_SWAP_1))
        amax = amax.maximumf(_row_move(amax, QUAD_SWAP_2))
        exponent = (amax.bitcast(fx.Int32) >> 23) & 0xFF
        scale = (exponent == 0).select(fx.Int32(-127), exponent - 129)
        scale = (scale < -127).select(fx.Int32(-127), scale)
        scale = (scale > 127).select(fx.Int32(127), scale)
        scale = (amax == 0.0).select(fx.Int32(0), scale)
        scale_exp = scale + 127
        mx_scale = (
            (scale_exp == 0)
            .select(fx.Int32(0x00400000), scale_exp << 23)
            .bitcast(fx.Float32)
        )

        v1 = [_row_move(x, QUAD_SWAP_1) for x in v]
        v2 = [_row_move(x, QUAD_SWAP_2) for x in v]
        v3 = [_row_move(x, QUAD_SWAP_1) for x in v2]
        even, odd = [], []
        for src in (v, v1, v2, v3):
            even += [src[2 * i] for i in range(4)]
            odd += [src[2 * i + 1] for i in range(4)]
        words = emit_f32_to_e2m3_native(
            fx.Vector.from_elements(even, fx.Float32),
            fx.Vector.from_elements(odd, fx.Float32),
            mx_scale,
        )
        zero = amax == 0.0
        words = [zero.select(fx.Int32(0), fx.Int32(words[i])) for i in range(6)]

        group = col // GROUP
        tile_row = row // TILE_ROWS
        rem = row % TILE_ROWS
        step = group // 4
        k_group = group % 4
        row16 = rem % 16
        block = (rem // 16) * 64 + k_group * 16 + row16
        tile = tile_row * self.nk_pad + step
        tile_word = tile * (PACKED_TILE_BYTES // 4)
        store = (self.qpos == 0) & (row < self.c_rows)
        oob_words = fx.Int32(self.packed_bytes // 4)
        c0 = store.select(tile_word + block * 4, oob_words)
        c1 = store.select(tile_word + 4096 + block * 2, oob_words)
        buf_copy_store(
            self.words4, c0, fx.Vector.from_elements(words[:4], fx.Int32), fx.Int32, 4
        )
        buf_copy_store(
            self.words2, c1, fx.Vector.from_elements(words[4:], fx.Int32), fx.Int32, 2
        )
        s_index = (
            tile * SCALE_TILE_BYTES
            + (rem // 128) * 512
            + k_group * 128
            + row16 * 8
            + (rem % 128) // 16
        )
        s_index = store.select(s_index, fx.Int32(self.scale_bytes))
        buf_copy_store(self.bytes, s_index, fx.Int8(scale_exp), fx.Int8)
