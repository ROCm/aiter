"""Continuous FP8 scaling for BF16 rows."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import range_constexpr


@cache
def build_query_quant(device, width):
    """Build a device-local launcher for contiguous BF16 query rows."""

    @flyc.kernel
    def rowwise_fp8_quant(query: fx.Tensor, values: fx.Tensor, scales: fx.Tensor):
        row = fx.block_idx.x
        lane = fx.thread_idx.x
        peak = fx.Float32(1e-10)
        elements = []
        for index in range_constexpr(width // 32):
            value = query[row, lane + index * 32].to(fx.Float32)
            peak = fx.maxnumf(peak, fx.absf(value))
            elements.append(value)
        for offset in (1, 2, 4, 8, 16):
            peak = fx.maxnumf(peak, peak.shuffle_xor(offset, 32))
        scale = peak * fx.Float32(1.0 / 448.0)
        inverse = fx.Float32(1.0) / scale
        for index in range_constexpr(width // 32):
            values[row, lane + index * 32] = (elements[index] * inverse).to(fx.Float8E4M3FN)
        if lane == 0:
            scales[row, 0] = scale

    @flyc.jit
    def launch(
        query: fx.Tensor, values: fx.Tensor, scales: fx.Tensor,
        rows: fx.Int32, stream: fx.Stream,
    ):
        rowwise_fp8_quant(query, values, scales).launch(
            grid=(rows, 1, 1), block=(32, 1, 1), stream=stream
        )

    return launch
