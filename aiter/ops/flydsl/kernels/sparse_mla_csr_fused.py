# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Batch online-softmax updates and share an FP32 merge within one workgroup."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr.typing import T


def _softmax_exp2(value, native):
    if native:
        # fx.exp2 includes range-repair code. The native lowering is faster for
        # nonpositive softmax differences. Both S16 and S32 are validated
        # against an independent FP32 reference and the original OPUS path.
        return fx.Float32(fx.rocdl.exp2(T.f32, value.ir_value()))
    return fx.exp2(value)


@cache
def build_fused_sparse_mla(device, width, splits=32, key_tile=None):
    assert width == 512 and splits in (16, 32)
    if key_tile is None:
        key_tile = 4 if splits == 16 else 2
    assert key_tile in (2, 4, 8)
    merge_waves = 8
    merge_vec = 2
    merge_accum = 4
    attention_vec = 8
    waves = splits
    vec = attention_vec
    count = width // (32 * vec)
    pitch = width + 4

    @fx.struct
    class Scratch:
        values: fx.Array[fx.Float32, waves * pitch, 16]

    @flyc.kernel(known_block_size=(32 * waves, 1, 1))
    def sparse_mla_csr_fused(
        query: fx.Tensor, prefix: fx.Tensor, prefix_ids: fx.Tensor,
        prefix_ptr: fx.Tensor, extend: fx.Tensor, extend_ids: fx.Tensor,
        extend_ptr: fx.Tensor, sink: fx.Tensor, output: fx.Tensor,
        scale: fx.Float32, heads: fx.Int32, prefix_rows: fx.Int32, extend_rows: fx.Int32,
    ):
        token = fx.block_idx.x
        head = fx.block_idx.y
        wave = fx.thread_idx.x // 32
        lane = fx.thread_idx.x % 32
        shared = fx.SharedAllocator().allocate(Scratch)
        partials = shared.values.peek().view(fx.make_layout(waves * pitch, 1))
        log2e = fx.Float32(1.4426950408889634)
        score_scale = scale * log2e
        base = (token * heads + head) * width + lane * vec
        queries = [
            fx.Vector(fx.add_offset(fx.get_iter(query), base + index * 256)
                      .load(T.vec(vec, T.bf16))).to(fx.Float32)
            for index in fx.range_constexpr(count)
        ]
        result = [fx.Vector.filled(vec, 0.0, fx.Float32).ir_value()
                  for index in fx.range_constexpr(count)]
        result += [(sink[head] * log2e).ir_value(),
                   (wave == 0).select(fx.Float32(1.0), fx.Float32(0.0)).ir_value()]
        for source in fx.range_constexpr(2):
            pool = (prefix, extend)[source]
            pool_rows = (prefix_rows, extend_rows)[source]
            indices = (prefix_ids, extend_ids)[source]
            pointers = (prefix_ptr, extend_ptr)[source]
            start = pointers[token] + wave * key_tile
            stop = pointers[token + 1]
            for position, state in range(start, stop, fx.Int32(waves * key_tile), init=result):
                values = []
                logits = []
                maximum = fx.Float32(state[count])
                for key in fx.range_constexpr(key_tile):
                    offset = fx.Int32(position) + key
                    slot = indices[(offset < stop).select(offset, pointers[token])]
                    valid = (offset < stop) & (slot >= 0) & (slot < pool_rows)
                    safe = valid.select(slot, fx.Int32(0))
                    key_values = [
                        valid.select(
                            fx.Vector(fx.add_offset(fx.get_iter(pool),
                                fx.Int64(safe) * width + lane * vec + index * 256)
                                .load(T.vec(vec, T.bf16))).to(fx.Float32),
                            fx.Vector.filled(vec, 0.0, fx.Float32),
                        )
                        for index in fx.range_constexpr(count)
                    ]
                    values.append(key_values)
                    dot = queries[0] * key_values[0]
                    for index in fx.range_constexpr(1, count):
                        dot = fx.fma(queries[index], key_values[index], dot)
                    terms = [dot[item] for item in fx.range_constexpr(vec)]
                    for level in fx.range_constexpr(vec.bit_length() - 1):
                        terms = [terms[2 * item] + terms[2 * item + 1]
                                 for item in fx.range_constexpr(vec >> (level + 1))]
                    score = terms[0]
                    for shift in (16, 8, 4, 2, 1):
                        score = score + score.shuffle_xor(shift, 32)
                    score = valid.select(score * score_scale, fx.Float32(float('-inf')))
                    logits.append(score)
                    maximum = fx.maxnumf(maximum, score)
                alpha = _softmax_exp2(fx.Float32(state[count]) - maximum, True)
                weights = [_softmax_exp2(logits[key] - maximum, True)
                           for key in fx.range_constexpr(key_tile)]
                total = fx.Float32(state[count + 1]) * alpha
                for key in fx.range_constexpr(key_tile):
                    total = total + weights[key]
                updated = []
                for index in fx.range_constexpr(count):
                    value = fx.Vector(state[index]) * alpha
                    for key in fx.range_constexpr(key_tile):
                        weight_vec = fx.Vector.filled(vec, weights[key], fx.Float32)
                        value = fx.fma(values[key][index], weight_vec, value)
                    updated.append(value.ir_value())
                result = yield updated + [maximum.ir_value(), total.ir_value()]
        for index in fx.range_constexpr(count):
            fx.add_offset(fx.get_iter(partials), wave * pitch + lane * vec + index * 256).store(fx.Vector(result[index]))
        if lane == 0:
            partials[wave * pitch + width] = fx.Float32(result[count])
            partials[wave * pitch + width + 1] = fx.Float32(result[count + 1])
        fx.gpu.barrier()
        if wave < merge_waves:
            valid = lane < waves
            slot = valid.select(lane, fx.Int32(0))
            peak = valid.select(partials[slot * pitch + width], fx.Float32(float('-inf')))
            total = valid.select(partials[slot * pitch + width + 1], fx.Float32(0.0))
            maximum = peak
            for shift in (16, 8, 4, 2, 1):
                maximum = fx.maxnumf(maximum, maximum.shuffle_xor(shift, 32))
            weight = _softmax_exp2(peak - maximum, True)
            denominator = weight * total
            for shift in (16, 8, 4, 2, 1):
                denominator = denominator + denominator.shuffle_xor(shift, 32)
            # Native rcp avoids the full division sequence for the softmax
            # denominator; correctness and timing are checked independently.
            inverse = fx.Float32(fx.rocdl.rcp(T.f32, denominator.ir_value()))
            for index in fx.range_constexpr(width // (32 * merge_vec * merge_waves)):
                col = lane * merge_vec + (wave + index * merge_waves) * (32 * merge_vec)
                accumulators = [fx.Vector.filled(merge_vec, 0.0, fx.Float32)
                                for item in fx.range_constexpr(merge_accum)]
                for split in fx.range_constexpr(waves):
                    peer = fx.Float32(fx.gpu.shuffle_idx(weight, split, 32))
                    part = fx.add_offset(fx.get_iter(partials), split * pitch + col).load(T.vec(merge_vec, T.f32))
                    item = split % merge_accum
                    accumulators[item] = fx.fma(fx.Vector(part),
                        fx.Vector.filled(merge_vec, peer, fx.Float32), accumulators[item])
                for level in fx.range_constexpr(merge_accum.bit_length() - 1):
                    accumulators = [accumulators[2 * item] + accumulators[2 * item + 1]
                                    for item in fx.range_constexpr(merge_accum >> (level + 1))]
                value = accumulators[0]
                target = (token * heads + head) * width + col
                fx.add_offset(fx.get_iter(output), target).store((value * inverse).to(fx.BFloat16))

    @flyc.jit
    def launch(
        query: fx.Tensor, prefix: fx.Tensor, prefix_ids: fx.Tensor,
        prefix_ptr: fx.Tensor, extend: fx.Tensor, extend_ids: fx.Tensor,
        extend_ptr: fx.Tensor, sink: fx.Tensor, output: fx.Tensor,
        scale: fx.Float32, tokens: fx.Int32, heads: fx.Int32,
        prefix_rows: fx.Int32, extend_rows: fx.Int32, stream: fx.Stream,
    ):
        sparse_mla_csr_fused(query, prefix, prefix_ids, prefix_ptr, extend, extend_ids,
                       extend_ptr, sink, output, scale, heads, prefix_rows, extend_rows).launch(
            grid=(tokens, heads, 1), block=(32 * waves, 1, 1), stream=stream)

    return launch
