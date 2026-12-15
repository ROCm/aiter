"""Wave32 dual RMSNorm with MXFP8 query output for V4.1 Flash."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import range_constexpr


def _partial(values):
    squares = [value * value for value in values]
    for stride in (2, 4, 8):
        for start in range(0, len(values) - stride, 2 * stride):
            for index in (start, start + 1):
                squares[index] = squares[index] + squares[index + stride]
    total = squares[0] + squares[1]
    for offset in (8, 4, 2, 1, 16):
        total = total + total.shuffle_xor(offset, 32)
    return total


def _norm(partials, base, width, epsilon):
    total = (partials[base] + partials[base + 2]) + (
        partials[base + 1] + partials[base + 3]
    )
    return fx.rsqrt(total / fx.Float32(width) + epsilon)


@cache
def build_dual_norm(device: int, query_stride: int, key_stride: int):
    """Keep compiled launchers local to each GPU and input layout."""

    @fx.struct
    class Scratch:
        sums: fx.Array[fx.Float32, 8, 16]

    @flyc.kernel
    def v41_dual_norm(
        query: fx.Tensor, key: fx.Tensor, query_weight: fx.Tensor,
        key_weight: fx.Tensor, quantized: fx.Tensor, scales: fx.Tensor,
        normalized: fx.Tensor, eps_query: fx.Float32, eps_key: fx.Float32,
        floor: fx.Float32,
    ):
        row = fx.block_idx.x
        thread = fx.thread_idx.x
        partials = fx.SharedAllocator().allocate(Scratch).sums.peek().view(fx.make_layout(8, 1))
        active = thread < 80
        start = active.select(thread * 16, fx.Int32(0))
        queries, keys = [], []
        for index in range_constexpr(16):
            value = query[row, start + index].to(fx.Float32)
            queries.append(active.select(value, fx.Float32(0.0)))
        for index in range_constexpr(4):
            keys.append(key[row, thread * 4 + index].to(fx.Float32))
        query_sum = _partial(queries)
        key_sum = _partial(keys)
        if thread % 32 == 0:
            partials[thread // 32] = query_sum
            partials[4 + thread // 32] = key_sum
        fx.gpu.barrier()
        query_norm = _norm(partials, 0, 1280, eps_query)
        key_norm = _norm(partials, 4, 512, eps_key)
        if active:
            peak = floor
            for index in range_constexpr(16):
                queries[index] = queries[index] * query_norm * query_weight[start + index].to(fx.Float32)
                peak = fx.maxnumf(peak, fx.absf(queries[index]))
            peak = fx.maxnumf(peak, peak.shuffle_xor(1, 32))
            exponent = ((peak.bitcast(fx.Int32) + 0x200000) >> 23) - 8
            scale = (exponent < 0).select(fx.Int32(0), exponent)
            multiplier = ((fx.Int32(254) - scale) << 23).bitcast(fx.Float32)
            for index in range_constexpr(16):
                scaled = fx.maxnumf(queries[index] * multiplier, fx.Float32(-448.0))
                scaled = fx.minnumf(scaled, fx.Float32(448.0))
                quantized[row, start + index] = scaled.to(fx.Float8E4M3FN)
            if thread % 2 == 0:
                scales[row, thread // 2] = scale.to(fx.Uint8)
        for group in range_constexpr(4):
            column = thread * 4 + group
            value = keys[group] * key_norm * key_weight[column].to(fx.Float32)
            bits = value.bitcast(fx.Int32)
            rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
            normalized[row, column] = rounded.bitcast(fx.Float32).to(fx.BFloat16)

    @flyc.jit
    def launch(
        query: fx.Tensor, key: fx.Tensor, query_weight: fx.Tensor,
        key_weight: fx.Tensor, quantized: fx.Tensor, scales: fx.Tensor,
        normalized: fx.Tensor, eps_query: fx.Float32, eps_key: fx.Float32,
        floor: fx.Float32, rows: fx.Int32, stream: fx.Stream,
    ):
        v41_dual_norm(
            query, key, query_weight, key_weight, quantized, scales, normalized,
            eps_query, eps_key, floor,
        ).launch(grid=(rows, 1, 1), block=(128, 1, 1), stream=stream)

    return launch
