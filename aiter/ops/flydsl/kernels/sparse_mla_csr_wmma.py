# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250 BF16 H64/D512 small-batch long-context sparse attention.

Use KV32/W1/S8 with Q LDS for N8, and KV64/W2/S128 with resident
global Q for oversized N1/N2 capacities. Both paths retain FP32
numerators, deferred scalar ID waits and two-head reductions.
The public dispatcher bounds each default scope.
"""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import range_constexpr
from flydsl.expr.rocdl import tdm_ops
from flydsl.expr.typing import T
from flydsl._mlir.dialects import llvm as _llvm

from aiter.ops.flydsl.kernels.mega_moe_gfx1250.tdm_gather_shim import make_tensor_gather_descriptor


def _registers(vector, size, dtype):
    result = fx.make_rmem_tensor(size, dtype)
    result.store(vector)
    return result


def _pair(buffer, offset):
    first = fx.add_offset(fx.get_iter(buffer), offset).load(T.vec(8, T.bf16))
    second = fx.add_offset(fx.get_iter(buffer), offset + 16).load(T.vec(8, T.bf16))
    return _registers(first.shuffle(second, list(range(16))), 16, fx.BFloat16)


def _exp2(value):
    # Use the native approximate exp2 intrinsic without LLVM range-repair code.
    # Online softmax bounds positive deltas; correctness is checked independently.
    return fx.Float32(fx.rocdl.exp2(T.f32, value.ir_value()))


def _load_ids512(buffer, offset):
    # FlyDSL 0.5.5 exposes count=1/4 scalar buffer loads only. The CDNA5
    # S_BUFFER_LOAD_B512 instruction is used by the original OPUS kernel.
    resource = fx.rocdl.get_buffer_rsrc(fx.get_iter(buffer))
    result = _llvm.inline_asm(T.vec(16, T.i32), [resource, fx.Int32(offset * 4).ir_value()],
        "s_buffer_load_b512 $0, $1, $2 offset:0x0 nv",
        "=&s,s,s", has_side_effects=True)
    return fx.Vector(result)


def _wait_ids512(packed):
    # FlyDSL 0.5.5 lacks a typed asynchronous 512-bit scalar buffer load.
    # Tied SGPR input/output makes every consumer depend on the completion
    # wait while independent mask loads can execute before it.
    result = _llvm.inline_asm(T.vec(16, T.i32), [packed.ir_value()],
        "s_wait_kmcnt 0", "=s,0", has_side_effects=True)
    return fx.Vector(result)


@cache
def build_wmma_sparse_mla(device, width, heads, waves, splits, kv_tile=32):
    assert width == 512 and heads == 64
    assert (waves, splits, kv_tile) in ((1, 8, 32), (2, 128, 64))
    pitch = width + 8
    tile_size = pitch * kv_tile
    query_base = tile_size * 2
    elements = query_base + 16 * waves * pitch if kv_tile == 32 else query_base
    levels = kv_tile.bit_length() - 2
    chunks = width // 16
    masks = kv_tile // 32
    score_blocks = kv_tile // 16
    from aiter.ops.flydsl.kernels.sparse_mla_merge import build_aligned, build_parallel
    if kv_tile == 32:
        merge = build_aligned(width, heads, splits, groups=2)
    else:
        merge = build_parallel(width, heads, splits, 256, 2, 2)

    @fx.struct
    class Scratch:
        values: fx.Array[fx.BFloat16, elements, 16]

    @flyc.jit
    def gather(pool, pool_rows, indices, position, stop, tile, tile_base, wave):
        descriptor_ids = fx.rocdl.make_buffer_tensor(indices, max_size=False)
        base_offset = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int32(position + wave * (kv_tile // waves))))
        packed_fragments = [_load_ids512(descriptor_ids, base_offset + fragment * 16)
                            for fragment in range_constexpr(2)]
        live_masks = []
        full = fx.Int32(1) != 0
        for phase in range_constexpr(masks):
            index = position + phase * 32 + fx.thread_idx.x % 32
            row = indices[(index < stop).select(index, position)]
            live = (index < stop) & (row >= 0) & (row < pool_rows)
            # FlyDSL 0.5.5 has no typed wave32 ballot helper.
            mask = fx.Int32(fx.rocdl.ballot(T.i32, live))
            live_masks.append(mask)
            full = full & (mask == -1)
        packed_fragments = [_wait_ids512(packed) for packed in packed_fragments]
        for phase in range_constexpr(kv_tile // (8 * waves)):
            offset = base_offset + phase * 8
            slots = [packed_fragments[(phase * 8 + item) // 16][(phase * 8 + item) % 16]
                     for item in range_constexpr(8)]
            rows = []
            for item in range_constexpr(8):
                valid = (offset + item < stop) & (slots[item] >= 0) & (slots[item] < pool_rows)
                rows.append(valid.select(slots[item], pool_rows))
            descriptor = make_tensor_gather_descriptor(
                global_ptr=pool, lds_memref=tile, row_indices=rows,
                row_width=width, tensor_dim0=width, tensor_dim1=pool_rows,
                stride=width, elem_bytes=2, pad_interval=width, pad_amount=8,
                index_size=32, gather_tile_dim1=8,
                lds_byte_offset=fx.Index((tile_base + (wave * (kv_tile // waves) + phase * 8) * pitch) * 2))
            tdm_ops.tensor_load_gather(descriptor)
        return live_masks

    @flyc.kernel(known_block_size=(32 * waves, 1, 1))
    def sparse_mla_csr(
        query: fx.Tensor, prefix: fx.Tensor, prefix_ids: fx.Tensor,
        prefix_ptr: fx.Tensor, extend: fx.Tensor, extend_ids: fx.Tensor,
        extend_ptr: fx.Tensor, sink: fx.Tensor, output: fx.Tensor, scale: fx.Float32,
        partials: fx.Tensor, prefix_rows: fx.Int32, extend_rows: fx.Int32, tokens: fx.Int32,
    ):
        # No typed HW_REG_WAVE_SCHED_MODE bit2 setter exists in FlyDSL 0.5.5.
        _llvm.inline_asm(T.i32, [], "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 2, 1), 1\ns_mov_b32 $0, 0", "=s", has_side_effects=True)
        token = fx.block_idx.x
        split = fx.block_idx.z
        thread = fx.thread_idx.x
        lane = thread % 32
        half = lane // 16
        head = (fx.block_idx.y * waves + thread // 32) * 16 + lane % 16
        shared = fx.SharedAllocator().allocate(Scratch)
        tile = shared.values.peek().view(fx.make_layout(elements, 1))
        atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
        base = (token * heads + head) * width + half * 8
        if fx.const_expr(kv_tile == 32):
            # Q is contiguous. Stage it coalesced, then preload the WMMA fragments.
            for item in range_constexpr(16 * waves * width // (32 * waves * 8)):
                offset = (item * (32 * waves) + thread) * 8
                target = (token * heads + fx.block_idx.y * (16 * waves)) * width + offset
                value = fx.add_offset(fx.get_iter(query), target).load(T.vec(8, T.bf16))
                padded_offset = (offset // width) * pitch + offset % width
                fx.add_offset(fx.get_iter(tile), query_base + padded_offset).store(value)
            fx.gpu.barrier()
            local_head = (thread // 32) * 16 + lane % 16
            query_fragments = [_pair(tile, query_base + local_head * pitch + half * 8 + step * 32)
                               for step in range_constexpr(16)]
        else:
            local_head = (thread // 32) * 16 + lane % 16
            query_fragments = [_pair(query, base + step * 32) for step in range_constexpr(width // 32)]
        results = [fx.Vector.filled(8, 0.0, fx.Float32).ir_value() for chunk in range_constexpr(chunks)]
        initial = (split == 0).select(fx.Float32(1.0), fx.Float32(0.0))
        log2e = fx.Float32(1.4426950408889634)
        score_scale = scale * log2e
        results += [(sink[head] * log2e).ir_value(), initial.ir_value()]
        for source in range_constexpr(2):
            pool = (prefix, extend)[source]
            pool_rows = (prefix_rows, extend_rows)[source]
            indices = (prefix_ids, extend_ids)[source]
            pointers = (prefix_ptr, extend_ptr)[source]
            stride = kv_tile * splits
            stop = pointers[token + 1]
            start = pointers[token] + split * kv_tile
            first_masks = [fx.Int32(0) for phase in range_constexpr(masks)]
            fx.gpu.barrier()
            if start < stop:
                first_masks = gather(pool, pool_rows, indices, start, stop, tile, fx.Int32(0), thread // 32)
            results = results + [v.ir_value() for v in first_masks]
            for position, state in range(start, stop, fx.Int32(stride), init=results):
                next_masks = [fx.Int32(0) for phase in range_constexpr(masks)]
                live_masks = [fx.Int32(state[chunks + 2 + phase]) for phase in range_constexpr(masks)]
                tile_base = ((fx.Int32(position) - start) // stride % 2) * tile_size
                tdm_ops.tensor_wait(0)
                fx.gpu.barrier()
                following = fx.Int32(position) + stride
                if following < stop:
                    next_masks = gather(pool, pool_rows, indices, following, stop, tile, tile_size - tile_base, thread // 32)
                needs_zero = live_masks[0] != -1
                for phase in range_constexpr(1, masks):
                    needs_zero = needs_zero | (live_masks[phase] != -1)
                if needs_zero:
                    for phase in range_constexpr(masks):
                        if ((live_masks[phase] >> lane) & 1) == 0:
                            for item in range_constexpr(width // (8 * waves)):
                                column = (item * waves + thread // 32) * 8
                                address = tile_base + (phase * 32 + lane) * pitch + column
                                fx.add_offset(fx.get_iter(tile), address).store(fx.Vector.filled(8, 0.0, fx.BFloat16))
                    fx.gpu.barrier()
                qk_partials = [[_registers(fx.Vector.filled(8, 0.0, fx.Float32), 8, fx.Float32)
                                for block in range_constexpr(score_blocks)]
                               for chain in range_constexpr(1)]
                for step in range_constexpr(width // 32):
                    query_fragment = query_fragments[step]
                    for block in range_constexpr(score_blocks):
                        key_fragment = _pair(tile, tile_base + (lane % 16 + block * 16) * pitch + half * 8 + step * 32)
                        fx.gemm(atom, qk_partials[step % 1][block], key_fragment, query_fragment,
                                qk_partials[step % 1][block])
                scores = []
                for block in range_constexpr(score_blocks):
                    value = fx.Vector(qk_partials[0][block].load())
                    for chain in range_constexpr(1, 1):
                        value = value + fx.Vector(qk_partials[chain][block].load())
                    scores.append(_registers(value, 8, fx.Float32))
                for block in range_constexpr(score_blocks):
                    scores[block].store(fx.Vector(scores[block].load()) * score_scale)
                if needs_zero:
                    for block in range_constexpr(score_blocks):
                        values = fx.Vector(scores[block].load())
                        filtered = [(((live_masks[block // 2] >> ((block % 2) * 16 + half * 8 + item)) & 1) != 0).select(
                            values[item], fx.Float32(float('-inf'))) for item in range_constexpr(8)]
                        scores[block].store(fx.Vector.from_elements(filtered, fx.Float32))
                previous = fx.Float32(state[chunks])
                peak = previous
                logits = [fx.Vector(scores[block].load())[item]
                          for block in range_constexpr(score_blocks) for item in range_constexpr(8)]
                maxima = logits
                for level in range_constexpr(levels):
                    maxima = [fx.maxnumf(maxima[2 * item], maxima[2 * item + 1])
                              for item in range_constexpr((kv_tile // 2) >> (level + 1))]
                peak = fx.maxnumf(previous, maxima[0])
                peak = fx.maxnumf(peak, peak.shuffle_xor(16, 32))
                # Keep a bounded reference exponent; only large increases rescale FP32 O.
                # FlyDSL 0.5.5 has no typed wave32 ballot helper.
                needs_rescale = fx.Int32(fx.rocdl.ballot(T.i32, peak - previous > 8.0)) != 0
                peak = needs_rescale.select(peak, previous)
                factor = _exp2(previous - peak)
                probabilities = []
                fp32_weights = []
                for item in range_constexpr(kv_tile // 2):
                    weight = _exp2(logits[item] - peak)
                    fp32_weights.append(weight)
                    probabilities.append(weight.to(fx.BFloat16))
                sums = fp32_weights
                for level in range_constexpr(levels):
                    sums = [sums[2 * item] + sums[2 * item + 1]
                            for item in range_constexpr((kv_tile // 2) >> (level + 1))]
                total = sums[0]
                total = total + total.shuffle_xor(16, 32) + factor * fx.Float32(state[chunks + 1])
                weight_tiles = [_registers(fx.Vector.from_elements(probabilities[phase * 16:(phase + 1) * 16], fx.BFloat16), 16, fx.BFloat16)
                                for phase in range_constexpr(masks)]
                scaled = [state[chunk] for chunk in range_constexpr(chunks)]
                if needs_rescale:
                    scaled = [(fx.Vector(state[chunk]) * factor).ir_value()
                              for chunk in range_constexpr(chunks)]
                updated = []
                for chunk in range_constexpr(chunks):
                    accum = _registers(fx.Vector(scaled[chunk]), 8, fx.Float32)
                    for phase in range_constexpr(masks):
                        transposed = []
                        for block in range_constexpr(2):
                            address = tile_base + (phase * 32 + block * 16 + half * 8 + lane % 8) * pitch + chunk * 16 + (lane % 16 // 8) * 8
                            pointer = fx.to_llvm_ptr(fx.add_offset(fx.get_iter(tile), address))
                            # fx.copy has no matrix-transpose load matching this WMMA fragment on 0.5.5.
                            transposed.append(fx.Vector(fx.rocdl.ds_load_tr16_b128(T.vec(8, T.bf16), pointer)))
                        values = _registers(transposed[0].shuffle(transposed[1], list(range(16))), 16, fx.BFloat16)
                        fx.gemm(atom, accum, values, weight_tiles[phase], accum)
                    updated.append(accum.load().ir_value())
                results = yield updated + [peak.ir_value(), total.ir_value()] + [v.ir_value() for v in next_masks]
            results = results[:chunks + 2]
        if fx.const_expr(splits == 1):
            inverse = fx.Float32(fx.rocdl.rcp(T.f32, fx.Float32(results[chunks + 1])))
            # KV is dead here; reuse its LDS allocation to coalesce output stores.
            fx.gpu.barrier()
            local_head = (thread // 32) * 16 + lane % 16
            for chunk in range_constexpr(chunks):
                normalized = (fx.Vector(results[chunk]) * inverse).to(fx.BFloat16)
                address = local_head * pitch + half * 8 + chunk * 16
                fx.add_offset(fx.get_iter(tile), address).store(normalized)
            fx.gpu.barrier()
            for item in range_constexpr(16 * waves * width // (32 * waves * 8)):
                offset = (item * (32 * waves) + thread) * 8
                padded_offset = (offset // width) * pitch + offset % width
                value = fx.add_offset(fx.get_iter(tile), padded_offset).load(T.vec(8, T.bf16))
                target = (token * heads + fx.block_idx.y * (16 * waves)) * width + offset
                fx.add_offset(fx.get_iter(output), target).store(value)
        else:
            if fx.const_expr(splits in (4, 8)):
                record = token * heads + head
                target = (record * splits + split) * width + half * 8
                for chunk in range_constexpr(chunks):
                    fx.add_offset(fx.get_iter(partials), target + chunk * 16).store(fx.Vector(results[chunk]))
                if half == 0:
                    stats = tokens * heads * splits * width + (record * splits + split) * 2
                    pair = fx.Vector.from_elements([fx.Float32(results[chunks]) / log2e,
                                                   fx.Float32(results[chunks + 1])], fx.Float32)
                    fx.add_offset(fx.get_iter(partials), stats).store(pair)
            else:
                target = ((token * heads + head) * splits + split) * (width + 4) + half * 8
                for chunk in range_constexpr(chunks):
                    fx.add_offset(fx.get_iter(partials), target + chunk * 16).store(fx.Vector(results[chunk]))
                if half == 0:
                    partials[token, head, split, width] = fx.Float32(results[chunks]) / log2e
                    partials[token, head, split, width + 1] = fx.Float32(results[chunks + 1])

    @flyc.jit
    def launch(
        query: fx.Tensor, prefix: fx.Tensor, prefix_ids: fx.Tensor,
        prefix_ptr: fx.Tensor, extend: fx.Tensor, extend_ids: fx.Tensor,
        extend_ptr: fx.Tensor, sink: fx.Tensor, output: fx.Tensor,
        scale: fx.Float32, tokens: fx.Int32, partials: fx.Tensor,
        prefix_rows: fx.Int32, extend_rows: fx.Int32, stream: fx.Stream,
    ):
        sparse_mla_csr(query, prefix, prefix_ids, prefix_ptr, extend, extend_ids, extend_ptr,
                        sink, output, scale, partials, prefix_rows, extend_rows, tokens).launch(
            grid=(tokens, heads // (16 * waves), splits), block=(32 * waves, 1, 1), stream=stream)
        if fx.const_expr(splits > 1):
            merge(partials, output, tokens, stream)

    return launch
