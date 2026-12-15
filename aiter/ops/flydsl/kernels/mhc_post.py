"""Multi-stream BF16 mHC post and reduction on gfx1250."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr


@cache
def build_post(mode: str, device: int, width: int, streams: int):
    """Specialize for the output layout and keep compiled handles device-local."""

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
        mhc_post_flydsl(output, hidden, residual, post, combination, pre).launch(
            grid=(rows, width // 256, 1), block=(256, 1, 1), stream=stream
        )

    return launch
