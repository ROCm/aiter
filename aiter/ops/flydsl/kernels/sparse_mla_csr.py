"""Wave32 two-source sparse attention with an online softmax."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr.typing import T


@cache
def build_sparse_mla(device, width, splits, merge_heads=None):
    """Assign a wave to each query head, retaining its entire output locally."""
    count = width // 32
    fast_merge = width == 512 and merge_heads == 64 and splits in (4, 8, 16, 32)
    aligned_merge = fast_merge and splits in (4, 8)

    @flyc.kernel
    def sparse_mla_csr(
        query: fx.Tensor, prefix: fx.Tensor, prefix_ids: fx.Tensor,
        prefix_ptr: fx.Tensor, extend: fx.Tensor, extend_ids: fx.Tensor,
        extend_ptr: fx.Tensor, sink: fx.Tensor, output: fx.Tensor,
        scale: fx.Float32, partials: fx.Tensor, tokens: fx.Int32,
    ):
        token = fx.block_idx.x
        head = fx.block_idx.y
        split = fx.block_idx.z
        lane = fx.thread_idx.x
        columns = [lane + 32 * index for index in fx.range_constexpr(count)]
        queries = [query[token, head, col].to(fx.Float32) for col in columns]
        initial = [fx.Float32(0.0).ir_value() for index in fx.range_constexpr(count)]
        initial += [sink[head].ir_value(), (split == 0).select(fx.Float32(1.0), fx.Float32(0.0)).ir_value()]
        result = initial
        for source in fx.range_constexpr(2):
            pool = (prefix, extend)[source]
            indices = (prefix_ids, extend_ids)[source]
            pointers = (prefix_ptr, extend_ptr)[source]
            start = pointers[token] + split
            stop = pointers[token + 1]
            for position, state in range(start, stop, fx.Int32(splits), init=result):
                slot = indices[fx.Int32(position)]
                valid = slot >= 0
                safe = valid.select(slot, fx.Int32(0))
                values = []
                score = fx.Float32(0.0)
                for index in fx.range_constexpr(count):
                    value = pool[safe, columns[index]].to(fx.Float32)
                    value = valid.select(value, fx.Float32(0.0))
                    score = score + queries[index] * value
                    values.append(value)
                for offset in (16, 8, 4, 2, 1):
                    score = score + score.shuffle_xor(offset, 32)
                score = valid.select(score * scale, fx.Float32(float('-inf')))
                previous = fx.Float32(state[count])
                maximum = previous.maximumf(score)
                alpha = fx.exp(previous - maximum)
                beta = fx.exp(score - maximum)
                updated = [
                    (fx.Float32(state[index]) * alpha + values[index] * beta).ir_value()
                    for index in fx.range_constexpr(count)
                ]
                total = fx.Float32(state[count + 1]) * alpha + beta
                result = yield updated + [maximum.ir_value(), total.ir_value()]
        if fx.const_expr(splits == 1):
            inverse = fx.Float32(1.0) / fx.Float32(result[count + 1])
            for index in fx.range_constexpr(count):
                value = fx.Float32(result[index]) * inverse
                output[token, head, columns[index]] = value.to(fx.BFloat16)
        else:
            if fx.const_expr(aligned_merge):
                # Payload rows have exactly 512 F32 elements; statistics follow
                # the complete payload region in the same allocation.
                record = token * merge_heads + head
                payload = (record * splits + split) * width
                for index in fx.range_constexpr(count):
                    fx.add_offset(fx.get_iter(partials), payload + columns[index]).store(fx.Float32(result[index]))
                if lane == 0:
                    stats = tokens * merge_heads * splits * width + (record * splits + split) * 2
                    pair = fx.Vector.from_elements([fx.Float32(result[count]), fx.Float32(result[count + 1])], fx.Float32)
                    fx.add_offset(fx.get_iter(partials), stats).store(pair)
            else:
                for index in fx.range_constexpr(count):
                    partials[token, head, split, columns[index]] = fx.Float32(result[index])
                if lane == 0:
                    partials[token, head, split, width] = fx.Float32(result[count])
                    partials[token, head, split, width + 1] = fx.Float32(result[count + 1])

    sparse_mla_merge = build_sparse_merge(width, splits)
    if fast_merge:
        from .sparse_mla_merge import build_sparse_mla_merge
        sparse_mla_merge = build_sparse_mla_merge(width, merge_heads, splits)

    @flyc.jit
    def launch(
        query: fx.Tensor, prefix: fx.Tensor, prefix_ids: fx.Tensor,
        prefix_ptr: fx.Tensor, extend: fx.Tensor, extend_ids: fx.Tensor,
        extend_ptr: fx.Tensor, sink: fx.Tensor, output: fx.Tensor,
        scale: fx.Float32, tokens: fx.Int32, heads: fx.Int32, partials: fx.Tensor, stream: fx.Stream,
    ):
        sparse_mla_csr(
            query, prefix, prefix_ids, prefix_ptr, extend, extend_ids,
            extend_ptr, sink, output, scale, partials, tokens,
        ).launch(grid=(tokens, heads, splits), block=(32, 1, 1), stream=stream)
        if fx.const_expr(splits > 1):
            if fx.const_expr(fast_merge):
                sparse_mla_merge(partials, output, tokens, stream)
            else:
                sparse_mla_merge(partials, output).launch(
                    grid=(tokens, heads, 1), block=(256, 1, 1), stream=stream
                )

    return launch


def build_sparse_merge(width, splits, vector_heads=None):
    """Combine partial softmax numerators and denominators in FP32."""
    @flyc.kernel
    def sparse_mla_merge(partials: fx.Tensor, output: fx.Tensor):
        token = fx.block_idx.x
        head = fx.block_idx.y
        lane = fx.thread_idx.x
        peaks = []
        totals = []
        if fx.const_expr(vector_heads is not None):
            token_start = token * vector_heads * splits * (width + 4)
            stats = token_start + vector_heads * splits * width + head * splits * 4
            for split in fx.range_constexpr(splits):
                pair = fx.add_offset(fx.get_iter(partials), stats + split * 4).load(T.vec(2, T.f32))
                peaks.append(fx.Vector(pair)[0])
                totals.append(fx.Vector(pair)[1])
        else:
            for split in fx.range_constexpr(splits):
                peaks.append(partials[token, head, split, width])
                totals.append(partials[token, head, split, width + 1])
        maximum = peaks[0]
        for split in fx.range_constexpr(1, splits):
            maximum = fx.maxnumf(maximum, peaks[split])
        denominator = fx.Float32(0.0)
        weights = []
        for split in fx.range_constexpr(splits):
            weight = fx.exp(peaks[split] - maximum)
            denominator = denominator + weight * totals[split]
            weights.append(weight)
        if fx.const_expr(vector_heads is not None):
            row = token * vector_heads + head
            value = fx.Vector.filled(4, 0.0, fx.Float32)
            for split in fx.range_constexpr(splits):
                offset = token_start + (head * splits + split) * width + lane * 4
                part = fx.add_offset(fx.get_iter(partials), offset).load(T.vec(4, T.f32))
                value = value + fx.Vector(part) * weights[split]
            result = value * (fx.Float32(1.0) / denominator)
            target = fx.add_offset(fx.get_iter(output), row * width + lane * 4)
            target.store(result.to(fx.BFloat16))
        else:
            for index in fx.range_constexpr(width // 256):
                column = lane + 256 * index
                value = fx.Float32(0.0)
                for split in fx.range_constexpr(splits):
                    value = value + weights[split] * partials[token, head, split, column]
                output[token, head, column] = (value / denominator).to(fx.BFloat16)

    return sparse_mla_merge
