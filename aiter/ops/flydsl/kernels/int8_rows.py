# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Symmetric per-row INT8, the activations of the 4-wave INT8 GEMM (``gemm_a8w8_int8_4wave``).

A row ``x`` of BF16 values with largest magnitude ``amax`` gives

    scale = amax / 127                                     FP32, one per row
    code = clamp(roundeven(x * (1 / scale)), -127, 127)    INT8, 0 for a row of zeros

in FP32. ``StoreRowInt8`` quantizes a row that one wave holds, for the kernels that make
the row (``norm_quant``) or read it (``compile_quantize_rows_int8``); the post-attention
monokernel, whose rows are spread over the ranks, uses the scale and the packing alone.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr

from .kernels_common import per_device_cache
from .tensor_shim import buf_copy_load, buf_copy_store, ptr_buf_tensor

WAVES = 4
CHUNK = 512  # columns per chunk of a row: 64 lanes x 8


def abs_max(amax, values):
    """The larger of ``amax`` and the magnitudes of the 8 FP32 ``values``."""
    for k in range_constexpr(8):
        amax = fx.max(amax, fmath.absf(values[k]))
    return amax


def lanes_max(value, lanes):
    """The maximum of ``value`` over each aligned group of ``lanes`` lanes, in all of them."""
    offset = lanes // 2
    while offset:
        value = fx.max(value, fx.gpu.shuffle_xor(value, offset, 64))
        offset //= 2
    return value


def row_scale(amax):
    """A row's scale and the factor its values take, from its largest magnitude."""
    scale = amax / fx.Float32(127.0)
    return scale, (amax > fx.Float32(0.0)).select(
        fx.Float32(1.0) / scale, fx.Float32(0.0)
    )


def pack_int8x8(values, factor):
    """8 FP32 ``values`` of a row as their codes, two Int32 words."""
    words = []
    for w in range(2):
        word = None
        for k in range(4):
            code = fmath.roundeven(values[4 * w + k] * factor)
            code = fx.min(fx.max(code, fx.Float32(-127.0)), fx.Float32(127.0))
            byte = (code.to(fx.Int32) & 255) << (8 * k)
            word = byte if word is None else word | byte
        words.append(word)
    return fx.Vector.from_elements(words, fx.Int32)


class StoreRowInt8:
    """Stores a row that one wave holds as INT8 and its scale: ``codes`` INT8 [rows, D],
    ``scales`` FP32 [rows] (Int64 device addresses). Lane ``l`` holds columns
    ``512 c + 8 l .. + 7`` of chunk ``c``. A row at or past ``rows`` is not stored."""

    def __init__(self, codes, scales, rows, D, lane):
        self.rows, self.units, self.lane = rows, D // 8, lane
        self.codes = ptr_buf_tensor(
            codes, fx.Int32, unit_elems=2, num_records_bytes=fx.Int64(rows) * D
        )
        self.scales = ptr_buf_tensor(
            scales, fx.Float32, num_records_bytes=fx.Int64(rows) * 4
        )

    def store(self, chunks, row):
        """``chunks``: the lane's 8 values of each chunk, FP32 as rounded to BF16."""
        amax = fx.Float32(0.0)
        for values in chunks:
            amax = abs_max(amax, values)
        scale, factor = row_scale(lanes_max(amax, 64))
        valid = row < self.rows
        base = valid.select(row, self.rows) * self.units
        for c, values in enumerate(chunks):
            unit = base + c * 64 + self.lane
            buf_copy_store(self.codes, unit, pack_int8x8(values, factor), fx.Int32, 2)
        index = (valid & (self.lane == 0)).select(row, self.rows)
        buf_copy_store(self.scales, index, scale, fx.Float32)


@per_device_cache
def compile_quantize_rows_int8(D):
    """Launcher ``(x, codes, scales, rows, stream)``: BF16 ``x`` [rows, D] as INT8 [rows, D]
    and FP32 row scales [rows], all Int64 device addresses. One wave per row."""
    if D <= 0 or D % CHUNK:
        raise ValueError(f"D must be a positive multiple of {CHUNK}, got {D}")

    @flyc.kernel(
        name=f"flydsl_quantize_rows_int8_d{D}", known_block_size=[WAVES * 64, 1, 1]
    )
    def kernel(x: fx.Int64, codes: fx.Int64, scales: fx.Int64, rows: fx.Int32):
        lane = fx.thread_idx.x % 64
        row = fx.Int32(fx.block_idx.x) * WAVES + fx.Int32(fx.thread_idx.x // 64)
        source = ptr_buf_tensor(
            x, fx.BFloat16, unit_elems=8, num_records_bytes=fx.Int64(rows) * (D * 2)
        )
        base = (row < rows).select(row, fx.Int32(0)) * (D // 8)
        chunks = [
            buf_copy_load(source, base + c * 64 + lane, fx.BFloat16, 8)
            for c in range(D // CHUNK)
        ]
        StoreRowInt8(codes, scales, rows, D, lane).store(
            [chunk.to(fx.Float32) for chunk in chunks], row
        )

    @flyc.jit
    def launch(
        x: fx.Int64,
        codes: fx.Int64,
        scales: fx.Int64,
        rows: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(x, codes, scales, rows).launch(
            grid=((rows + WAVES - 1) // WAVES, 1, 1),
            block=(WAVES * 64, 1, 1),
            stream=stream,
        )

    return launch
