"""In-place GPT-J rotation of a contiguous rotary tail."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr.typing import T


@cache
def build_cached_rope(device, head_width, heads, pairs, cache_rows):
    """Specialize the compiled handle for the original head strides."""
    packed = min(4, pairs & -pairs) if heads > 1 else 1
    lanes = pairs // packed
    group = min(heads & -heads, 1 << ((256 // lanes).bit_length() - 1))

    @flyc.kernel
    def cached_interleaved_rope(
        hidden: fx.Pointer,
        positions: fx.Tensor,
        cosine: fx.Pointer,
        sine: fx.Pointer,
    ):
        row = fx.block_idx.x
        head = fx.block_idx.y * group + fx.thread_idx.x // lanes
        pair = fx.thread_idx.x % lanes * packed
        column = head_width - 2 * pairs + pair * 2
        position = positions[row]
        base = (fx.Int64(row) * heads + fx.Int64(head)) * head_width
        address = fx.add_offset(hidden, base + fx.Int64(column))
        values = address.load(T.vec(2 * packed, T.bf16))
        if (position >= fx.Int64(0)) & (position < fx.Int64(cache_rows)):
            index = position * pairs + fx.Int64(pair)
            cos_ptr = fx.add_offset(cosine, index)
            sin_ptr = fx.add_offset(sine, index)
            cosines = cos_ptr.load(T.vec(packed, T.bf16))
            sines = sin_ptr.load(T.vec(packed, T.bf16))
            result = []
            for item in fx.range_constexpr(packed):
                real = cosines[item].to(fx.Float32)
                imag = sines[item].to(fx.Float32)
                even = values[2 * item].to(fx.Float32)
                odd = values[2 * item + 1].to(fx.Float32)
                result.append(fx.fma(-odd, imag, even * real))
                result.append(fx.fma(even, imag, odd * real))
            rotated = fx.Vector.from_elements(result, fx.Float32)
            address.store(rotated.to(fx.BFloat16))

    @flyc.jit
    def launch(
        hidden: fx.Tensor,
        positions: fx.Tensor,
        cosine: fx.Tensor,
        sine: fx.Tensor,
        rows: fx.Int32,
        stream: fx.Stream,
    ):
        cached_interleaved_rope(
            fx.get_iter(hidden), positions, fx.get_iter(cosine), fx.get_iter(sine)
        ).launch(
            grid=(rows, heads // group, 1), block=(lanes * group, 1, 1), stream=stream
        )

    return launch
