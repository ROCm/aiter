"""In-place GPT-J rotation of a contiguous rotary tail."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx


def _round_bf16(value):
    bits = value.bitcast(fx.Int32)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return rounded.bitcast(fx.Float32).to(fx.BFloat16)


@cache
def build_cached_rope(device, head_width, heads, pairs, cache_rows):
    """Specialize the compiled handle for the original head strides."""

    @flyc.kernel
    def cached_interleaved_rope(
        hidden: fx.Tensor, positions: fx.Tensor, cosine: fx.Tensor, sine: fx.Tensor,
    ):
        row = fx.block_idx.x
        head = fx.block_idx.y
        pair = fx.thread_idx.x
        column = head_width - 2 * pairs + pair * 2
        position = positions[row]
        if (position >= fx.Int64(0)) & (position < fx.Int64(cache_rows)):
            index = position.to(fx.Int32)
            real = cosine[index, pair].to(fx.Float32)
            imag = sine[index, pair].to(fx.Float32)
            even = hidden[row, head, column].to(fx.Float32)
            odd = hidden[row, head, column + 1].to(fx.Float32)
            hidden[row, head, column] = _round_bf16(fx.fma(-odd, imag, even * real))
            hidden[row, head, column + 1] = _round_bf16(fx.fma(even, imag, odd * real))

    @flyc.jit
    def launch(
        hidden: fx.Tensor, positions: fx.Tensor, cosine: fx.Tensor,
        sine: fx.Tensor, rows: fx.Int32, stream: fx.Stream,
    ):
        cached_interleaved_rope(hidden, positions, cosine, sine).launch(
            grid=(rows, heads, 1), block=(pairs, 1, 1), stream=stream
        )

    return launch
