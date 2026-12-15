"""Interleaved inverse rotary embedding and group-32 MXFP8 quantization."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx


@cache
def build_inverse_rope(device, width, pairs, cache_rows):
    """Compile one wave per group of 32 consecutive head elements."""

    threads = min(width & -width, 256)
    first_rotary = width - pairs * 2

    @flyc.kernel
    def inverse_rope_mxfp8(
        hidden: fx.Tensor, positions: fx.Tensor, cosine: fx.Tensor,
        sine: fx.Tensor, output: fx.Tensor, scales: fx.Tensor,
    ):
        row = fx.block_idx.x
        head = fx.block_idx.y
        column = fx.thread_idx.x + fx.block_idx.z * threads
        value = hidden[row, head, column].to(fx.Float32)
        if column >= first_rotary:
            raw = positions[row]
            bounded = (raw < fx.Int64(0)).select(fx.Int64(0), raw)
            position = (bounded >= fx.Int64(cache_rows)).select(
                fx.Int64(cache_rows - 1), bounded
            ).to(fx.Int32)
            pair = (column - first_rotary) // 2
            real = cosine[position, pair].to(fx.Float32)
            imag = sine[position, pair].to(fx.Float32)
            signed = (column % 2 == 0).select(imag, -imag)
            value = fx.fma(value.shuffle_xor(1, 32), signed, value * real)
        peak = fx.maxnumf(fx.absf(value), fx.Float32(1e-10))
        for offset in (1, 2, 4, 8, 16):
            peak = fx.maxnumf(peak, peak.shuffle_xor(offset, 32))
        bits = peak.bitcast(fx.Int32)
        code = (bits >> 23) - 8 + ((bits & 0x7FFFFF) > 0x600000).select(
            fx.Int32(1), fx.Int32(0)
        )
        multiplier = ((fx.Int32(254) - code) << 23).bitcast(fx.Float32)
        output[row, head, column] = (value * multiplier).to(fx.Float8E4M3FN)
        if column % 32 == 0:
            scales[row, head, column // 32] = code.to(fx.Uint8)

    @flyc.jit
    def launch(
        hidden: fx.Tensor, positions: fx.Tensor, cosine: fx.Tensor,
        sine: fx.Tensor, output: fx.Tensor, scales: fx.Tensor,
        rows: fx.Int32, heads: fx.Int32, stream: fx.Stream,
    ):
        inverse_rope_mxfp8(hidden, positions, cosine, sine, output, scales).launch(
            grid=(rows, heads, width // threads), block=(threads, 1, 1), stream=stream
        )

    return launch
