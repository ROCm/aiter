"""Wave32 delayed mHC projection, Sinkhorn gates and normalized pre-mix."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr


def _rounded(value):
    bits = value.bitcast(fx.Int32)
    even = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    return even.bitcast(fx.Float32)


@flyc.jit
def _block_sum(total, thread, partials):
    for offset in (16, 8, 4, 2, 1):
        total = total + total.shuffle_xor(offset, 32)
    if thread % 32 == 0:
        partials[thread // 32] = total
    fx.gpu.barrier()
    total = partials[0]
    for index in range_constexpr(1, 8):
        total = total + partials[index]
    return total


@cache
def build_mhc(device, width, repeats, quantize, small_batch):
    """Specialize the four-stream operator for a hidden width and output mode."""
    @fx.struct
    class Scratch:
        sums: fx.Array[fx.Float32, 8, 16]

    @flyc.kernel
    def mhc_projection(residual: fx.Tensor, packed: fx.Tensor, sums: fx.Tensor):
        row = fx.block_idx.x
        gate = fx.block_idx.y
        thread = fx.thread_idx.x
        partials = fx.SharedAllocator().allocate(Scratch).sums.peek().view(fx.make_layout(8, 1))
        high = (gate < 16).select(fx.Int32(0), fx.Int32(2))
        low = (gate < 16).select(fx.Int32(1), fx.Int32(2))
        high_row = gate % 16
        low_row = (gate < 16).select(gate, gate % 8 + 8)
        elements = (8 if width % 512 == 0 else 4) if small_batch else 1
        result = [fx.Float32(0.0).ir_value() for item in range_constexpr(elements)]
        for step, state in range(fx.Int32(0), fx.Int32(width // (64 * elements)), fx.Int32(1), init=result):
            index = (fx.Int32(step) * 256 + thread) * elements
            stream = index // width
            column = index % width
            tile = column // 32
            group = column % 32 // 8
            lane = column % 8
            updated = []
            for item in range_constexpr(elements):
                value = residual[row, stream, column + item].to(fx.Float32)
                upper = packed[tile, stream, high, group, high_row, lane + item].to(fx.Float32)
                lower = packed[tile, stream, low, group, low_row, lane + item].to(fx.Float32)
                weight = (gate == 24).select(value, upper + lower)
                updated.append(fx.fma(value, weight, fx.Float32(state[item])).ir_value())
            result = yield updated
        if const_expr(elements == 1):
            local = fx.Float32(result)
        else:
            local = fx.Float32(result[0])
        for item in range_constexpr(1, elements):
            local = local + fx.Float32(result[item])
        total = _block_sum(local, thread, partials)
        if thread == 0:
            sums[row, gate] = total

    @flyc.kernel
    def mhc_gates(
        sums: fx.Tensor, scale: fx.Tensor, base: fx.Tensor, post: fx.Tensor,
        comb: fx.Tensor, pre: fx.Tensor, epsilon: fx.Float32, pre_eps: fx.Float32,
        sink_eps: fx.Float32, multiplier: fx.Float32,
    ):
        row = fx.block_idx.x
        lane = fx.thread_idx.x
        index = lane % 16
        norm = fx.rsqrt(sums[row, 24] / fx.Float32(4 * width) + epsilon)
        if lane < 4:
            before = sums[row, lane] * norm * scale[0] + base[lane]
            after = sums[row, lane + 4] * norm * scale[1] + base[lane + 4]
            pre[row, lane] = fx.Float32(1.0) / (fx.exp(-before) + 1.0) + pre_eps
            post[row, lane] = multiplier / (fx.exp(-after) + 1.0)
        logit = sums[row, index + 8] * norm * scale[2] + base[index + 8]
        peak = fx.maxnumf(logit, logit.shuffle_xor(1, 32))
        peak = fx.maxnumf(peak, peak.shuffle_xor(2, 32))
        value = fx.exp(logit - peak)
        for iteration in range_constexpr(repeats):
            total = value + value.shuffle_xor(1, 32)
            total = total + total.shuffle_xor(2, 32)
            if const_expr(iteration == 0):
                value = value / total + sink_eps
            else:
                value = value / (total + sink_eps)
            total = value + value.shuffle_xor(4, 32)
            total = total + total.shuffle_xor(8, 32)
            value = value / (total + sink_eps)
        if lane < 16:
            comb[row, lane] = value

    @flyc.kernel
    def mhc_normalize(
        residual: fx.Tensor, pre: fx.Tensor, weight: fx.Tensor, output: fx.Tensor,
        quant: fx.Tensor, scales: fx.Tensor, epsilon: fx.Float32,
    ):
        row = fx.block_idx.x
        thread = fx.thread_idx.x
        partials = fx.SharedAllocator().allocate(Scratch).sums.peek().view(fx.make_layout(8, 1))
        total = fx.Float32(0.0)
        values = []
        for index in range_constexpr(width // 256):
            column = thread + 256 * index
            mixed = fx.Float32(0.0)
            for stream in range_constexpr(4):
                mixed = mixed + residual[row, stream, column].to(fx.Float32) * pre[row, stream]
            rounded = _rounded(mixed)
            values.append(rounded)
            total = total + rounded * rounded
        norm = fx.rsqrt(_block_sum(total, thread, partials) / fx.Float32(width) + epsilon)
        for index in range_constexpr(width // 256):
            column = thread + 256 * index
            value = _rounded(values[index] * norm * weight[column].to(fx.Float32))
            output[row, column] = value.to(fx.BFloat16)
            if const_expr(quantize):
                peak = fx.maxnumf(fx.absf(value), fx.Float32(1e-10))
                for offset in (16, 8, 4, 2, 1):
                    peak = fx.maxnumf(peak, peak.shuffle_xor(offset, 32))
                exponent = ((peak.bitcast(fx.Int32) + 0x1FFFFF) >> 23) - 8
                inverse = ((fx.Int32(254) - exponent) << 23).bitcast(fx.Float32)
                quant[row, column] = (value * inverse).to(fx.Float8E4M3FN)
                if thread % 32 == 0:
                    scales[row, column // 32] = exponent.to(fx.Uint8)

    @flyc.jit
    def launch(
        residual: fx.Tensor, packed: fx.Tensor, sums: fx.Tensor, scale: fx.Tensor,
        base: fx.Tensor, post: fx.Tensor, comb: fx.Tensor, pre: fx.Tensor,
        previous: fx.Tensor, weight: fx.Tensor, output: fx.Tensor, quant: fx.Tensor,
        scales: fx.Tensor, epsilon: fx.Float32, pre_eps: fx.Float32,
        sink_eps: fx.Float32, multiplier: fx.Float32, norm_eps: fx.Float32,
        rows: fx.Int32, stream: fx.Stream,
    ):
        mhc_projection(residual, packed, sums).launch(
            grid=(rows, 25, 1), block=(256, 1, 1), stream=stream
        )
        mhc_gates(sums, scale, base, post, comb, pre, epsilon, pre_eps, sink_eps, multiplier).launch(
            grid=(rows, 1, 1), block=(32, 1, 1), stream=stream
        )
        mhc_normalize(residual, previous, weight, output, quant, scales, norm_eps).launch(
            grid=(rows, 1, 1), block=(256, 1, 1), stream=stream
        )

    return launch
