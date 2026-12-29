"""Continuous FP8 scaling for contiguous BF16 rows."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T


@cache
def build_query_quant(device, width):
    """Quantize several complete rows per workgroup without an LDS reduction."""
    elements = 32
    lanes = width // elements
    threads = 256
    rows_per_block = threads // lanes

    @flyc.kernel(known_block_size=(threads, 1, 1))
    def rowwise_fp8_quant(
        query: fx.Pointer, values: fx.Pointer, scales: fx.Pointer, rows: fx.Int32
    ):
        row = fx.block_idx.x * rows_per_block + fx.thread_idx.x // lanes
        lane = fx.thread_idx.x % lanes
        if row < rows:
            offset = row.to(fx.Int64) * width + lane * elements
            packed = fx.add_offset(query, offset).load(T.vec(elements, T.bf16))
            peaks = []
            for i in range_constexpr(elements):
                peaks.append(fx.absf(packed[i].to(fx.Float32)))
            for level in range_constexpr(elements.bit_length() - 1):
                next_peaks = []
                for i in range_constexpr(elements >> (level + 1)):
                    next_peaks.append(fx.maxnumf(peaks[i * 2], peaks[i * 2 + 1]))
                peaks = next_peaks
            peak = peaks[0]
            for level in range_constexpr(lanes.bit_length() - 1):
                peak = fx.maxnumf(peak, peak.shuffle_xor(1 << level, 32))
            peak = fx.maxnumf(peak, fx.Float32(1e-10))
            scale = peak * fx.Float32(1.0 / 448.0)
            # FlyDSL 0.5.5 has no typed approximate reciprocal; typed division
            # is slower on the captured shapes. The amax floor keeps scale
            # normal, and quantization retains nearest-FP8 rounding accuracy.
            inverse = fx.Float32(fx.rocdl.rcp(T.f32, scale))
            quantized = packed.to(fx.Float32) * inverse
            fx.add_offset(values, offset).store(quantized.to(fx.Float8E4M3FN))
            if lane == 0:
                fx.add_offset(scales, row).store(scale)

    @flyc.jit
    def launch(
        query: fx.Tensor,
        values: fx.Tensor,
        scales: fx.Tensor,
        rows: fx.Int32,
        stream: fx.Stream,
    ):
        rowwise_fp8_quant(
            fx.get_iter(query), fx.get_iter(values), fx.get_iter(scales), rows
        ).launch(
            grid=((rows + rows_per_block - 1) // rows_per_block, 1, 1),
            block=(threads, 1, 1),
            stream=stream,
        )

    return launch
