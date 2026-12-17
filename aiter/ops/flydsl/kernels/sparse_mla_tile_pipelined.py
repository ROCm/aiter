"""gfx1250 N256 BF16 sparse prefill with KV128 and FP32 online softmax."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import range_constexpr
from flydsl.expr.rocdl import tdm_ops
from flydsl.expr.typing import T
from flydsl._mlir.dialects import llvm as _llvm

from aiter.ops.flydsl.kernels.mega_moe_gfx1250.tdm_gather_shim import make_tensor_gather_descriptor
from aiter.ops.flydsl.kernels.sparse_mla_csr import build_sparse_merge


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


def issue_ids(indices, position, wave):
    checked = fx.rocdl.make_buffer_tensor(indices, max_size=False)
    offset = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int32(position + wave * 32)))
    return [_load_ids512(checked, offset + fragment * 16) for fragment in range_constexpr(2)]


def _schedule(vector):
    # Tie one score fragment while bounding compiler motion of the next LDS loads.
    raw = vector.ir_value()
    return fx.Vector(_llvm.inline_asm(raw.type, [raw], "", "=v,0,~{memory}", has_side_effects=True))


@cache
def build_pipelined_sparse_mla(device, width, heads, waves, splits, kv_tile=128):
    assert width == 512 and heads == 64 and waves == 4 and splits == 1 and kv_tile == 128
    pitch = width + 8
    # Native traits place the second 32-row half 160 KiB after the first.
    # Each half has two 64*520*2-byte slots: 296960 bytes in total.
    tile_size = pitch * 64
    segment_pitch = 160 * 1024 // 2
    query_sector = 64 * 1024 // 2
    elements = segment_pitch + 2 * tile_size
    chunks = width // 16
    masks = kv_tile // 32
    score_blocks = kv_tile // 16
    merge = None

    @fx.struct
    class Scratch:
        values: fx.Array[fx.BFloat16, elements, 16]

    @flyc.jit
    def gather(pool, pool_rows, indices, position, stop, tile, tile_base, wave, prefetched):
        base_offset = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int32(position + wave * (kv_tile // waves))))
        packed = prefetched
        live_masks = []
        for phase in range_constexpr(masks):
            index = position + phase * 32 + fx.thread_idx.x % 32
            row = indices[(index < stop).select(index, stop - 1)]
            live = (index < stop) & (row >= 0) & (row < pool_rows)
            # FlyDSL 0.5.5 has no typed wave32 ballot helper.
            live_masks.append(fx.Int32(fx.rocdl.ballot(T.i32, live)))
        packed = [_wait_ids512(fragment) for fragment in packed]
        for phase in range_constexpr(kv_tile // (8 * waves)):
            offset = base_offset + phase * 8
            slots = [packed[(phase * 8 + item) // 16][(phase * 8 + item) % 16]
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
                lds_byte_offset=fx.Index((tile_base + (wave // 2) * segment_pitch + ((wave % 2) * 32 + phase * 8) * pitch) * 2))
            tdm_ops.tensor_load_gather(descriptor)
        return live_masks

    @flyc.kernel(known_block_size=(32 * waves, 1, 1))
    def sparse_mla_tile(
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
        rotation = (thread // 32) % 2 if fx.const_expr(True) else fx.Int32(0)
        # Q is read once from a separate 64 KiB sector per wave, then its LDS
        # storage is reused by KV. Both barriers precede all TDM gathers.
        for item in range_constexpr(16 * width // (32 * 8)):
            offset = (item * 32 + lane) * 8
            target = (token * heads + fx.block_idx.y * (16 * waves) + (thread // 32) * 16) * width + offset
            value = fx.add_offset(fx.get_iter(query), target).load(T.vec(8, T.bf16))
            address = (thread // 32) * query_sector + (offset // width) * pitch + offset % width
            fx.add_offset(fx.get_iter(tile), address).store(value)
        fx.gpu.barrier()
        query_fragments = [_pair(tile, (thread // 32) * query_sector + (lane % 16) * pitch + half * 8 + step * 32)
                           for step in range_constexpr(width // 32)]
        fx.gpu.barrier()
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
            second_masks = [fx.Int32(0) for phase in range_constexpr(masks)]
            fx.gpu.barrier()
            if start < stop:
                first_masks = gather(pool, pool_rows, indices, start, stop, tile, fx.Int32(0), thread // 32, issue_ids(indices, start, thread // 32))
            if start + stride < stop:
                second_masks = gather(pool, pool_rows, indices, start + stride, stop, tile, fx.Int32(tile_size), thread // 32, issue_ids(indices, start + stride, thread // 32))
            results = results + [v.ir_value() for v in first_masks + second_masks]
            for position, state in range(start, stop, fx.Int32(stride), init=results):
                next_masks = [fx.Int32(state[chunks + 2 + masks + phase]) for phase in range_constexpr(masks)]
                future_masks = [fx.Int32(0) for phase in range_constexpr(masks)]
                live_masks = [fx.Int32(state[chunks + 2 + phase]) for phase in range_constexpr(masks)]
                rotated_masks = [(rotation == 0).select(live_masks[phase], live_masks[(phase + 2) % masks])
                                 for phase in range_constexpr(masks)]
                tile_base = ((fx.Int32(position) - start) // stride % 2) * tile_size
                following = fx.Int32(position) + stride
                future = fx.Int32(position) + stride * 2
                prefetched = [fx.Vector.filled(16, 0, fx.Int32) for fragment in range_constexpr(2)]
                if future < stop:
                    prefetched = issue_ids(indices, future, thread // 32)
                if following < stop:
                    # Four gathers per wave remain for the following KV128 tile.
                    # CDNA5 ISA 10.11.1 guarantees in-wave tensor completion order.
                    tdm_ops.tensor_wait(4)
                else:
                    tdm_ops.tensor_wait(0)
                fx.gpu.barrier()
                needs_zero = live_masks[0] != -1
                for phase in range_constexpr(1, masks):
                    needs_zero = needs_zero | (live_masks[phase] != -1)
                if needs_zero:
                    for phase in range_constexpr(masks):
                        if ((live_masks[phase] >> lane) & 1) == 0:
                            for item in range_constexpr(width // (8 * waves)):
                                column = (item * waves + thread // 32) * 8
                                address = tile_base + (phase // 2) * segment_pitch + ((phase % 2) * 32 + lane) * pitch + column
                                fx.add_offset(fx.get_iter(tile), address).store(fx.Vector.filled(8, 0.0, fx.BFloat16))
                    fx.gpu.barrier()
                qk_partials = [[_registers(fx.Vector.filled(8, 0.0, fx.Float32), 8, fx.Float32)
                                for block in range_constexpr(score_blocks)]
                               for chain in range_constexpr(1)]
                for step in range_constexpr(width // 32):
                    if fx.const_expr(step < 16):
                        query_fragment = query_fragments[step]
                    else:
                        query_fragment = _pair(query, base + step * 32)
                    for block in range_constexpr(score_blocks):
                        key_fragment = _pair(tile, tile_base + ((block // 4 + rotation) % 2) * segment_pitch + (lane % 16 + (block % 4) * 16) * pitch + half * 8 + step * 32)
                        fx.gemm(atom, qk_partials[step % 1][block], key_fragment, query_fragment,
                                qk_partials[step % 1][block])
                    if fx.const_expr((step + 1) % 8 == 0 and step + 1 < width // 32):
                        qk_partials[0][0].store(_schedule(fx.Vector(qk_partials[0][0].load())))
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
                        filtered = [(((rotated_masks[block // 2] >> ((block % 2) * 16 + half * 8 + item)) & 1) != 0).select(
                            values[item], fx.Float32(float('-inf'))) for item in range_constexpr(8)]
                        scores[block].store(fx.Vector.from_elements(filtered, fx.Float32))
                previous = fx.Float32(state[chunks])
                peak = previous
                logits = [fx.Vector(scores[block].load())[item]
                          for block in range_constexpr(score_blocks) for item in range_constexpr(8)]
                maxima = logits
                for level in range_constexpr(6):
                    maxima = [fx.maxnumf(maxima[2 * item], maxima[2 * item + 1])
                              for item in range_constexpr(64 >> (level + 1))]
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
                for level in range_constexpr(6):
                    sums = [sums[2 * item] + sums[2 * item + 1]
                            for item in range_constexpr(64 >> (level + 1))]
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
                            address = tile_base + ((phase // 2 + rotation) % 2) * segment_pitch + ((phase % 2) * 32 + block * 16 + half * 8 + lane % 8) * pitch + chunk * 16 + (lane % 16 // 8) * 8
                            pointer = fx.to_llvm_ptr(fx.add_offset(fx.get_iter(tile), address))
                            # fx.copy has no matrix-transpose load matching this WMMA fragment on 0.5.5.
                            transposed.append(fx.Vector(fx.rocdl.ds_load_tr16_b128(T.vec(8, T.bf16), pointer)))
                        values = _registers(transposed[0].shuffle(transposed[1], list(range(16))), 16, fx.BFloat16)
                        fx.gemm(atom, accum, values, weight_tiles[phase], accum)
                    updated.append(accum.load().ir_value())
                # Every wave has finished reading this slot before its reuse.
                fx.gpu.barrier()
                if future < stop:
                    future_masks = gather(pool, pool_rows, indices, future, stop, tile,
                                          tile_base, thread // 32, prefetched)
                results = yield updated + [peak.ir_value(), total.ir_value()] + [v.ir_value() for v in next_masks + future_masks]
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
        sparse_mla_tile(query, prefix, prefix_ids, prefix_ptr, extend, extend_ids, extend_ptr,
                        sink, output, scale, partials, prefix_rows, extend_rows, tokens).launch(
            grid=(tokens, heads // (16 * waves), splits), block=(32 * waves, 1, 1), stream=stream)
        if fx.const_expr(splits > 1):
            merge(partials, output, tokens, stream)

    return launch
