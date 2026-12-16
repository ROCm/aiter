"""Wave32 delayed mHC projection, Sinkhorn gates and normalized pre-mix."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T


def _fragment(tensor, offset, spacing):
    pointer = fx.get_iter(tensor)
    first = fx.add_offset(pointer, offset).load(T.vec(8, T.bf16))
    second = fx.add_offset(pointer, offset + spacing).load(T.vec(8, T.bf16))
    registers = fx.make_rmem_tensor(16, fx.BFloat16)
    registers.store(first.shuffle(second, list(range(16))))
    return registers


def _normalize_gate(value, denominator):
    """Correct the estimated quotient with its fused residual."""
    reciprocal = fx.Float32(fx.rocdl.rcp(T.f32, denominator.ir_value()))
    estimate = value * reciprocal
    residual = fx.fma(-estimate, denominator, value)
    return fx.fma(residual, reciprocal, estimate)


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
def build_mhc(device, width, repeats, quantize, fuse_post, splits, prefill=False):
    """Specialize the four-stream operator for a hidden width and output mode."""
    @fx.struct
    class Scratch:
        sums: fx.Array[fx.Float32, 8, 16]

    @flyc.kernel
    def mhc_wmma(
        residual: fx.Tensor, packed: fx.Tensor, parts: fx.Tensor, rows: fx.Int32,
        original: fx.Tensor, hidden: fx.Tensor, previous_post: fx.Tensor,
        previous_comb: fx.Tensor,
    ):
        lane = fx.thread_idx.x
        split = fx.block_idx.y
        row = fx.block_idx.x * 16 + lane % 16
        safe_row = (row < rows).select(row, fx.Int32(0))
        half = lane // 16
        atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
        result = [fx.Vector.filled(8, 0.0, fx.Float32).ir_value() for index in range_constexpr(2)]
        result.append(fx.Float32(0.0).ir_value())
        stride = 2 if const_expr(prefill) else 1
        for step, state in range(fx.Int32(0), fx.Int32(width // (8 * splits)), fx.Int32(stride), init=result):
            tile = split + fx.Int32(step) * splits
            source = tile % 4
            group = tile // 4
            column = group * 32 + half * 8
            destination = (safe_row * 4 + source) * width + column
            if const_expr(fuse_post):
                inputs = []
                for stream in range_constexpr(4):
                    address = (safe_row * 4 + stream) * width + column
                    inputs.append(_fragment(original, address, 16).load().to(fx.Float32))
                value = _fragment(hidden, safe_row * width + column, 16).load().to(fx.Float32)
                factor = fx.Vector.filled(16, previous_post[safe_row, source], fx.Float32)
                mixed = fx.fma(value, factor, inputs[0] * previous_comb[safe_row, 0, source])
                for stream in range_constexpr(1, 4):
                    factor = fx.Vector.filled(16, previous_comb[safe_row, stream, source], fx.Float32)
                    mixed = fx.fma(inputs[stream], factor, mixed)
                rounded = [_rounded(mixed[item]).to(fx.BFloat16) for item in range_constexpr(16)]
                activation = fx.make_rmem_tensor(16, fx.BFloat16)
                activation.store(fx.Vector.from_elements(rounded, fx.BFloat16))
                if row < rows:
                    for segment in range_constexpr(2):
                        pointer = fx.add_offset(fx.get_iter(residual), destination + segment * 16)
                        pointer.store(fx.Vector.from_elements(rounded[segment * 8:segment * 8 + 8], fx.BFloat16))
            else:
                activation = _fragment(residual, destination, 16)
            offset = tile * 1536 + half * 128 + lane % 16 * 8
            accumulators = []
            for index in range_constexpr(2):
                registers = fx.make_rmem_tensor(8, fx.Float32)
                registers.store(fx.Vector(state[index]))
                accumulators.append(registers)
            for operand in range_constexpr(3):
                weights = _fragment(packed, offset + operand * 512, 256)
                target = accumulators[operand // 2]
                fx.gemm(atom, target, weights, activation, target)
            values = activation.load().to(fx.Float32)
            norm = fx.Float32(state[2])
            if const_expr(prefill):
                second = _fragment(residual, destination + splits * 8, 16)
                for operand in range_constexpr(3):
                    weights = _fragment(packed, offset + splits * 1536 + operand * 512, 256)
                    target = accumulators[operand // 2]
                    fx.gemm(atom, target, weights, second, target)
                subtotal = fx.Float32(0.0)
                other = second.load().to(fx.Float32)
                for item in range_constexpr(16):
                    norm = fx.fma(values[item], values[item], norm)
                    subtotal = fx.fma(other[item], other[item], subtotal)
                norm = norm + subtotal
            else:
                for item in range_constexpr(16):
                    norm = fx.fma(values[item], values[item], norm)
            result = yield [accumulators[0].load().ir_value(), accumulators[1].load().ir_value(), norm.ir_value()]
        norm = fx.Float32(result[2])
        norm = norm + norm.shuffle_xor(16, 32)
        tail = fx.Vector(result[1])
        if row < rows:
            for item in range_constexpr(8):
                parts[row, split, half * 8 + item] = fx.Vector(result[0])[item]
                parts[row, split, 16 + half * 8 + item] = tail[item]
            if half == 0:
                parts[row, split, 32] = norm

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
        elements = 8 if width % 512 == 0 else 4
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

    parallel_gates = fuse_post and width % 1024 == 0 and splits == 128
    parallel_gates = parallel_gates or (prefill and splits == 64)
    gate_rows = 1 if parallel_gates else 8
    gates_first = prefill and not parallel_gates

    @fx.struct
    class GateScratch:
        partials: fx.Array[fx.Float32, 264, 16]

    @flyc.jit
    def reduce_gate_splits(parts: fx.Tensor, row: fx.Int32, partials: fx.Tensor):
        wave = fx.thread_idx.x // 32
        lane = fx.thread_idx.x % 32
        total = fx.Float32(0.0)
        squares = fx.Float32(0.0)
        for offset in range_constexpr(splits // 8):
            split = wave * (splits // 8) + offset
            total = total + parts[row, split, lane]
            squares = squares + parts[row, split, 32]
        partials[wave * 33 + lane] = total
        if lane == 0:
            partials[wave * 33 + 32] = squares
        fx.gpu.barrier()

    @flyc.jit
    def mhc_gates(
        sums: fx.Tensor, parts: fx.Tensor, scale: fx.Tensor, base: fx.Tensor, post: fx.Tensor,
        comb: fx.Tensor, pre: fx.Tensor, epsilon: fx.Float32, pre_eps: fx.Float32,
        sink_eps: fx.Float32, multiplier: fx.Float32, row: fx.Int32, partials: fx.Tensor,
    ):
        lane = fx.thread_idx.x % 32
        index = lane % 16
        if const_expr(splits > 0):
            total = fx.Float32(0.0)
            squares = fx.Float32(0.0)
            if const_expr(parallel_gates):
                total = partials[lane]
                squares = partials[32]
                for group in range_constexpr(1, 8):
                    total = total + partials[group * 33 + lane]
                    squares = squares + partials[group * 33 + 32]
            else:
                for split in range_constexpr(splits):
                    total = total + parts[row, split, lane]
                    squares = squares + parts[row, split, 32]
            paired = total.shuffle_xor(8, 32)
            projected = (lane < 16).select(total, total + paired)
            before_sum = projected
            after_sum = projected.shuffle_xor(4, 32)
            lower = projected.shuffle_xor(8, 32)
            upper = projected.shuffle_xor(24, 32)
            combination_sum = (index < 8).select(lower, upper)
        else:
            squares = sums[row, 24]
            before_sum = sums[row, lane % 4]
            after_sum = sums[row, lane % 4 + 4]
            combination_sum = sums[row, index + 8]
        norm = fx.rsqrt(squares / fx.Float32(4 * width) + epsilon)
        if lane < 4:
            before = before_sum * norm * scale[0] + base[lane]
            after = after_sum * norm * scale[1] + base[lane + 4]
            pre[row, lane] = fx.Float32(1.0) / (fx.exp(-before) + 1.0) + pre_eps
            post[row, lane] = multiplier / (fx.exp(-after) + 1.0)
        logit = combination_sum * norm * scale[2] + base[index + 8]
        peak = fx.maxnumf(logit, logit.shuffle_xor(1, 32))
        peak = fx.maxnumf(peak, peak.shuffle_xor(2, 32))
        value = fx.exp(logit - peak)
        for iteration in range_constexpr(repeats):
            total = value + value.shuffle_xor(1, 32)
            total = total + total.shuffle_xor(2, 32)
            if const_expr(iteration == 0):
                value = _normalize_gate(value, total) + sink_eps
            else:
                value = _normalize_gate(value, total + sink_eps)
            total = value + value.shuffle_xor(4, 32)
            total = total + total.shuffle_xor(8, 32)
            value = _normalize_gate(value, total + sink_eps)
        if lane < 16:
            comb[row, lane] = value

    vectorize_norm = width % 1024 == 0

    @flyc.jit
    def mhc_normalize_vector(
        residual: fx.Tensor, pre: fx.Tensor, weight: fx.Tensor, output: fx.Tensor,
        quant: fx.Tensor, scales: fx.Tensor,
        epsilon: fx.Float32, partials: fx.Tensor, row: fx.Int32,
    ):
        thread = fx.thread_idx.x
        vector_type = T.vec(4, T.bf16)
        total = fx.Float32(0.0)
        values = []
        for index in range_constexpr(width // 1024):
            column = thread * 4 + 1024 * index
            mixed = fx.Vector.filled(4, 0.0, fx.Float32)
            for stream in range_constexpr(4):
                offset = (row * 4 + stream) * width + column
                inputs = fx.add_offset(fx.get_iter(residual), offset).load(vector_type)
                mixed = mixed + inputs.to(fx.Float32) * pre[row, stream]
            for item in range_constexpr(4):
                rounded = _rounded(mixed[item])
                values.append(rounded)
                total = total + rounded * rounded
        norm = fx.rsqrt(_block_sum(total, thread, partials) / fx.Float32(width) + epsilon)
        for index in range_constexpr(width // 1024):
            column = thread * 4 + 1024 * index
            weights = fx.add_offset(fx.get_iter(weight), column).load(vector_type)
            result = []
            for item in range_constexpr(4):
                value = values[index * 4 + item] * norm * weights[item].to(fx.Float32)
                result.append(_rounded(value))
            packed = fx.Vector.from_elements(result, fx.Float32)
            fx.add_offset(fx.get_iter(output), row * width + column).store(
                packed.to(fx.BFloat16)
            )
            if const_expr(quantize):
                peak = fx.Float32(1e-10)
                for item in range_constexpr(4):
                    peak = fx.maxnumf(peak, fx.absf(result[item]))
                for offset in (4, 2, 1):
                    peak = fx.maxnumf(peak, peak.shuffle_xor(offset, 32))
                exponent = ((peak.bitcast(fx.Int32) + 0x1FFFFF) >> 23) - 8
                inverse = ((fx.Int32(254) - exponent) << 23).bitcast(fx.Float32)
                target = fx.add_offset(fx.get_iter(quant), row * width + column)
                target.store((packed * inverse).to(fx.Float8E4M3FN))
                if thread % 8 == 0:
                    scales[row, column // 32] = exponent.to(fx.Uint8)

    @flyc.jit
    def mhc_normalize(
        residual: fx.Tensor, pre: fx.Tensor, weight: fx.Tensor, output: fx.Tensor,
        quant: fx.Tensor, scales: fx.Tensor, epsilon: fx.Float32, partials: fx.Tensor,
        row: fx.Int32,
    ):
        thread = fx.thread_idx.x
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

    @flyc.kernel
    def mhc_finalize(
        sums: fx.Tensor, parts: fx.Tensor, scale: fx.Tensor, base: fx.Tensor,
        post: fx.Tensor, comb: fx.Tensor, pre: fx.Tensor, epsilon: fx.Float32,
        pre_eps: fx.Float32, sink_eps: fx.Float32, multiplier: fx.Float32,
        residual: fx.Tensor, previous: fx.Tensor, weight: fx.Tensor,
        output: fx.Tensor, quant: fx.Tensor, scales: fx.Tensor, norm_eps: fx.Float32,
        rows: fx.Int32,
    ):
        if const_expr(parallel_gates):
            partials = fx.SharedAllocator().allocate(GateScratch).partials.peek().view(
                fx.make_layout(264, 1)
            )
            is_gate = fx.block_idx.x % 2 == 0
            norm_row = fx.block_idx.x // 2
        else:
            partials = fx.SharedAllocator().allocate(Scratch).sums.peek().view(
                fx.make_layout(8, 1)
            )
            if const_expr(gates_first):
                gate_blocks = (rows + 7) // 8
                is_gate = fx.block_idx.x < gate_blocks
                norm_row = fx.block_idx.x - gate_blocks
            else:
                is_gate = fx.block_idx.x >= rows
                norm_row = fx.block_idx.x
        if is_gate:
            if const_expr(parallel_gates):
                gate_row = fx.block_idx.x // 2
                reduce_gate_splits(parts, gate_row, partials)
                active = fx.thread_idx.x < 32
            else:
                block = fx.block_idx.x if const_expr(gates_first) else fx.block_idx.x - rows
                gate_row = block * 8 + fx.thread_idx.x // 32
                active = gate_row < rows
            if active:
                mhc_gates(sums, parts, scale, base, post, comb, pre, epsilon,
                          pre_eps, sink_eps, multiplier, gate_row, partials)
        else:
            if const_expr(vectorize_norm):
                mhc_normalize_vector(residual, previous, weight, output, quant, scales,
                                     norm_eps, partials, norm_row)
            else:
                mhc_normalize(residual, previous, weight, output, quant, scales, norm_eps, partials, norm_row)

    @flyc.jit
    def launch(
        residual: fx.Tensor, packed: fx.Tensor, sums: fx.Tensor, scale: fx.Tensor,
        base: fx.Tensor, post: fx.Tensor, comb: fx.Tensor, pre: fx.Tensor,
        previous: fx.Tensor, weight: fx.Tensor, output: fx.Tensor, quant: fx.Tensor,
        scales: fx.Tensor, epsilon: fx.Float32, pre_eps: fx.Float32,
        sink_eps: fx.Float32, multiplier: fx.Float32, norm_eps: fx.Float32,
        parts: fx.Tensor, rows: fx.Int32, original: fx.Tensor, hidden: fx.Tensor,
        previous_post: fx.Tensor, previous_comb: fx.Tensor, stream: fx.Stream,
    ):
        if const_expr(splits > 0):
            mhc_wmma(residual, packed, parts, rows, original, hidden, previous_post, previous_comb).launch(
                grid=((rows + 15) // 16, splits, 1), block=(32, 1, 1), stream=stream
            )
        else:
            mhc_projection(residual, packed, sums).launch(
                grid=(rows, 25, 1), block=(256, 1, 1), stream=stream
            )
        mhc_finalize(
            sums, parts, scale, base, post, comb, pre, epsilon, pre_eps, sink_eps,
            multiplier, residual, previous, weight, output, quant, scales, norm_eps, rows,
        ).launch(
            grid=(rows + (rows + gate_rows - 1) // gate_rows, 1, 1),
            block=(256, 1, 1), stream=stream,
        )

    return launch
