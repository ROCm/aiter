"""Interleaved inverse rotary embedding and group-32 MXFP8 quantization."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T


@cache
def build_inverse_rope(device, width, pairs, cache_rows):
    """Keep rotary pairs local and reduce each MXFP8 group within a wave."""

    elements = min(8 if pairs >= 64 else 4, 2 * (pairs & -pairs))
    lanes = 32 // elements
    threads = width // elements
    if threads > 256:
        threads = min(threads & -threads, 256)
    first_rotary = width - pairs * 2

    @flyc.kernel
    def inverse_rope_mxfp8(
        hidden: fx.Pointer, positions: fx.Pointer, cosine: fx.Pointer,
        sine: fx.Pointer, output: fx.Pointer, scales: fx.Pointer, heads: fx.Int32,
    ):
        row = fx.block_idx.x
        head = fx.block_idx.y
        raw = fx.Int64(fx.add_offset(positions, row).load())
        column = (fx.thread_idx.x + fx.block_idx.z * threads) * elements
        head_index = row.to(fx.Int64) * heads + head
        offset = head_index * width + column
        packed = fx.add_offset(hidden, offset).load(T.vec(elements, T.bf16))
        values = []
        for index in range_constexpr(elements):
            values.append(packed[index].to(fx.Float32))
        if column >= first_rotary:
            bounded = (raw < fx.Int64(0)).select(fx.Int64(0), raw)
            position = (bounded >= fx.Int64(cache_rows)).select(
                fx.Int64(cache_rows - 1), bounded
            )
            pair = position * pairs + (column - first_rotary) // 2
            for index in range_constexpr(elements // 2):
                real = fx.add_offset(cosine, pair + index).load().to(fx.Float32)
                imag = fx.add_offset(sine, pair + index).load().to(fx.Float32)
                even = values[2 * index]
                odd = values[2 * index + 1]
                values[2 * index] = fx.fma(odd, imag, even * real)
                values[2 * index + 1] = fx.fma(even, -imag, odd * real)
        peak = fx.Float32(1e-10)
        for index in range_constexpr(elements):
            peak = fx.maxnumf(fx.absf(values[index]), peak)
        for stage in range_constexpr(lanes.bit_length() - 1):
            peak = fx.maxnumf(peak, peak.shuffle_xor(1 << stage, 32))
        bits = peak.bitcast(fx.Int32)
        code = (bits >> 23) - 8 + ((bits & 0x7FFFFF) > 0x600000).select(
            fx.Int32(1), fx.Int32(0)
        )
        multiplier = ((fx.Int32(254) - code) << 23).bitcast(fx.Float32)
        for index in range_constexpr(elements):
            values[index] = values[index] * multiplier
        fx.add_offset(output, offset).store(
            fx.Vector.from_elements(values, fx.Float32).to(fx.Float8E4M3FN)
        )
        if column % 32 == 0:
            scale_index = head_index * (width // 32) + column // 32
            fx.add_offset(scales, scale_index).store(code.to(fx.Uint8))

    @flyc.jit
    def launch(
        hidden: fx.Tensor, positions: fx.Tensor, cosine: fx.Tensor,
        sine: fx.Tensor, output: fx.Tensor, scales: fx.Tensor,
        rows: fx.Int32, heads: fx.Int32, stream: fx.Stream,
    ):
        inverse_rope_mxfp8(
            fx.get_iter(hidden), fx.get_iter(positions), fx.get_iter(cosine),
            fx.get_iter(sine), fx.get_iter(output), fx.get_iter(scales), heads,
        ).launch(
            grid=(rows, heads, width // (threads * elements)),
            block=(threads, 1, 1), stream=stream
        )

    return launch
