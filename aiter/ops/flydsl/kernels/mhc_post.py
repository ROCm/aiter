"""Multi-stream BF16 mHC post and reduction on gfx1250."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T


@cache
def build_post(mode: str, device: int, width: int, streams: int, wide: bool = False):
    """Specialize for the output layout and keep compiled handles device-local."""
    vector_rne = mode == "post" and streams == 4 and width == 5120 and not wide
    vector_width = 16 if wide else 8
    tile_width = vector_width * 32

    @flyc.kernel
    def mhc_post_vector(
        output: fx.Tensor, hidden: fx.Tensor, residual: fx.Tensor,
        post: fx.Tensor, combination: fx.Tensor,
    ):
        row = fx.block_idx.x
        column = fx.block_idx.y * tile_width + fx.thread_idx.x * vector_width
        vector_type = T.vec(vector_width, T.bf16)
        post_values = []
        combination_values = []
        if const_expr(vector_rne):
            # Read the token's coefficients before the output stores.
            for dest in range_constexpr(streams):
                post_values.append(post[row, dest])
            for source in range_constexpr(streams):
                source_values = []
                for dest in range_constexpr(streams):
                    source_values.append(combination[row, source, dest])
                combination_values.append(source_values)
        value = fx.add_offset(fx.get_iter(hidden), row * width + column).load(vector_type)
        inputs = []
        for source in range_constexpr(streams):
            offset = (row * streams + source) * width + column
            vector = fx.add_offset(fx.get_iter(residual), offset).load(vector_type)
            inputs.append(vector.to(fx.Float32))
        for dest in range_constexpr(streams):
            if const_expr(vector_rne):
                first = inputs[0] * combination_values[0][dest]
                factor = fx.Vector.filled(vector_width, post_values[dest], fx.Float32)
            else:
                first = inputs[0] * combination[row, 0, dest]
                factor = fx.Vector.filled(vector_width, post[row, dest], fx.Float32)
            mixed = fx.fma(value.to(fx.Float32), factor, first)
            for source in range_constexpr(1, streams):
                if const_expr(vector_rne):
                    factor = fx.Vector.filled(vector_width, combination_values[source][dest], fx.Float32)
                else:
                    factor = fx.Vector.filled(vector_width, combination[row, source, dest], fx.Float32)
                mixed = fx.fma(inputs[source], factor, mixed)
            offset = (row * streams + dest) * width + column
            target = fx.add_offset(fx.get_iter(output), offset)
            if const_expr(wide):
                target.store(mixed.to(fx.BFloat16))
            elif const_expr(vector_rne):
                bits = mixed.bitcast(fx.Int32)
                even = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
                target.store(even.bitcast(fx.Float32).to(fx.BFloat16))
            else:
                rounded = []
                for item in range_constexpr(8):
                    bits = mixed[item].bitcast(fx.Int32)
                    even = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
                    rounded.append(even.bitcast(fx.Float32).to(fx.BFloat16))
                target.store(fx.Vector.from_elements(rounded, fx.BFloat16))

    @flyc.kernel
    def mhc_post_flydsl(
        output: fx.Tensor,
        hidden: fx.Tensor,
        residual: fx.Tensor,
        post: fx.Tensor,
        combination: fx.Tensor,
        pre: fx.Tensor,
    ):
        row = fx.block_idx.x
        column = fx.block_idx.y * 256 + fx.thread_idx.x
        value = hidden[row, column].to(fx.Float32)
        total = fx.Float32(0.0)
        for dest in range_constexpr(streams):
            first = residual[row, 0, column].to(fx.Float32)
            mixed = fx.fma(value, post[row, dest], first * combination[row, 0, dest])
            for source in range_constexpr(1, streams):
                stream = residual[row, source, column].to(fx.Float32)
                mixed = fx.fma(stream, combination[row, source, dest], mixed)
            bits = mixed.bitcast(fx.Int32)
            even = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
            rounded = even.bitcast(fx.Float32).to(fx.BFloat16)
            if const_expr(mode == "post"):
                output[row, dest, column] = rounded
            elif const_expr(mode == "weighted"):
                total = total + rounded.to(fx.Float32) * pre[row, dest]
            else:
                total = total + rounded.to(fx.Float32)
        if const_expr(mode == "mean"):
            total = total * fx.Float32(1.0 / streams)
        if const_expr(mode != "post"):
            bits = total.bitcast(fx.Int32)
            even = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
            output[row, column] = even.bitcast(fx.Float32).to(fx.BFloat16)

    @flyc.jit
    def launch(
        output: fx.Tensor,
        hidden: fx.Tensor,
        residual: fx.Tensor,
        post: fx.Tensor,
        combination: fx.Tensor,
        pre: fx.Tensor,
        rows: fx.Int32,
        stream: fx.Stream,
    ):
        if const_expr(mode == "post"):
            mhc_post_vector(output, hidden, residual, post, combination).launch(
                grid=(rows, width // tile_width, 1), block=(32, 1, 1), stream=stream
            )
        else:
            mhc_post_flydsl(output, hidden, residual, post, combination, pre).launch(
                grid=(rows, width // 256, 1), block=(256, 1, 1), stream=stream
            )

    return launch
