"""Wave32 two-source sparse attention with an online softmax."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx


@cache
def build_sparse_mla(device, width):
    """Assign a wave to each query head, retaining its entire output locally."""
    count = width // 32

    @flyc.kernel
    def sparse_mla_csr(
        query: fx.Tensor, prefix: fx.Tensor, prefix_ids: fx.Tensor,
        prefix_ptr: fx.Tensor, extend: fx.Tensor, extend_ids: fx.Tensor,
        extend_ptr: fx.Tensor, sink: fx.Tensor, output: fx.Tensor,
        scale: fx.Float32,
    ):
        token = fx.block_idx.x
        head = fx.block_idx.y
        lane = fx.thread_idx.x
        columns = [lane + 32 * index for index in fx.range_constexpr(count)]
        queries = [query[token, head, col].to(fx.Float32) for col in columns]
        initial = [fx.Float32(0.0).ir_value() for index in fx.range_constexpr(count)]
        initial += [sink[head].ir_value(), fx.Float32(1.0).ir_value()]
        result = initial
        for source in fx.range_constexpr(2):
            pool = (prefix, extend)[source]
            indices = (prefix_ids, extend_ids)[source]
            pointers = (prefix_ptr, extend_ptr)[source]
            start = pointers[token]
            stop = pointers[token + 1]
            for position, state in range(start, stop, fx.Int32(1), init=result):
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
        inverse = fx.Float32(1.0) / fx.Float32(result[count + 1])
        for index in fx.range_constexpr(count):
            value = fx.Float32(result[index]) * inverse
            output[token, head, columns[index]] = value.to(fx.BFloat16)

    @flyc.jit
    def launch(
        query: fx.Tensor, prefix: fx.Tensor, prefix_ids: fx.Tensor,
        prefix_ptr: fx.Tensor, extend: fx.Tensor, extend_ids: fx.Tensor,
        extend_ptr: fx.Tensor, sink: fx.Tensor, output: fx.Tensor,
        scale: fx.Float32, tokens: fx.Int32, heads: fx.Int32, stream: fx.Stream,
    ):
        sparse_mla_csr(
            query, prefix, prefix_ids, prefix_ptr, extend, extend_ids,
            extend_ptr, sink, output, scale,
        ).launch(grid=(tokens, heads, 1), block=(32, 1, 1), stream=stream)

    return launch
