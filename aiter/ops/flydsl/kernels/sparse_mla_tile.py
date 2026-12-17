"""Wave32 WMMA two-source sparse attention over groups of sixteen heads."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import range_constexpr
from flydsl.expr.rocdl import tdm_ops
from flydsl.expr.typing import T

from .mega_moe_gfx1250.tdm_gather_shim import make_tensor_gather_descriptor
from .sparse_mla_csr import build_sparse_merge


def _registers(vector, size, dtype):
    result = fx.make_rmem_tensor(size, dtype)
    result.store(vector)
    return result


def _pair(buffer, offset):
    first = fx.add_offset(fx.get_iter(buffer), offset).load(T.vec(8, T.bf16))
    second = fx.add_offset(fx.get_iter(buffer), offset + 16).load(T.vec(8, T.bf16))
    return _registers(first.shuffle(second, list(range(16))), 16, fx.BFloat16)


@cache
def build_tiled_sparse_mla(device, width, heads, waves, splits, optimized_merge=False):
    """Share a tile of KV rows across the heads assigned to the workgroup."""
    pitch = width + 8
    pipeline = width in (256, 512) and waves == 4
    tile_size = pitch * 32
    elements = tile_size * (2 if pipeline else 1)
    chunks = width // 16
    separate_extend = splits in (5, 7, 9)
    use_exp2 = width == 512 and heads == 64 and splits == 8
    fast_merge = optimized_merge and width == 512 and heads == 64 and splits in (4, 8, 16, 32)
    aligned_merge = fast_merge and splits in (4, 8)
    vector_merge = aligned_merge or (pipeline and width == 512 and heads == 64 and splits in (5, 7, 8, 9))
    merge = build_sparse_merge(width, splits, heads if vector_merge else None)
    merge_threads = 128 if vector_merge else 256
    if fast_merge:
        from .sparse_mla_merge import build_sparse_mla_merge
        merge = build_sparse_mla_merge(width, heads, splits)

    @fx.struct
    class Scratch:
        values: fx.Array[fx.BFloat16, elements, 16]

    def validity_mask(live):
        """Use a wave32 ballot because fx.gpu lacks a typed lane-mask reduction."""
        return fx.Int32(fx.rocdl.ballot(T.i32, live))

    def gather(pool, pool_rows, indices, position, stop, tile, tile_base, wave):
        first_row = wave * 8
        index = position + fx.thread_idx.x % 32
        row = indices[(index < stop).select(index, position)]
        in_pool = (row >= 0) & (row < pool_rows)
        live = (index < stop) & in_pool
        safe_row = in_pool.select(row, fx.Int32(0))
        rows = [
            fx.Int32(fx.gpu.shuffle_idx(safe_row, first_row + item, 32))
            for item in range_constexpr(8)
        ]
        descriptor = make_tensor_gather_descriptor(
            global_ptr=pool, lds_memref=tile, row_indices=rows,
            row_width=width, tensor_dim0=width, tensor_dim1=pool_rows,
            stride=width, elem_bytes=2, pad_interval=width, pad_amount=8,
            index_size=32, gather_tile_dim1=8,
            lds_byte_offset=fx.Index((tile_base + first_row * pitch) * 2),
        )
        tdm_ops.tensor_load_gather(descriptor)
        return validity_mask(live)

    @flyc.kernel
    def sparse_mla_tile(
        query: fx.Tensor, prefix: fx.Tensor, prefix_ids: fx.Tensor,
        prefix_ptr: fx.Tensor, extend: fx.Tensor, extend_ids: fx.Tensor,
        extend_ptr: fx.Tensor, sink: fx.Tensor, output: fx.Tensor, scale: fx.Float32,
        partials: fx.Tensor, prefix_rows: fx.Int32, extend_rows: fx.Int32, tokens: fx.Int32,
    ):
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
        query_tiles = [_pair(query, base + step * 32) for step in range_constexpr(width // 32)]
        results = [fx.Vector.filled(8, 0.0, fx.Float32).ir_value() for chunk in range_constexpr(chunks)]
        initial = (split == 0).select(fx.Float32(1.0), fx.Float32(0.0))
        log2e = fx.Float32(1.4426950408889634)
        score_scale = scale * log2e if use_exp2 else scale
        sink_score = sink[head] * log2e if use_exp2 else sink[head]
        results += [sink_score.ir_value(), initial.ir_value()]
        for source in range_constexpr(2):
            pool = (prefix, extend)[source]
            pool_rows = (prefix_rows, extend_rows)[source]
            indices = (prefix_ids, extend_ids)[source]
            pointers = (prefix_ptr, extend_ptr)[source]
            stride = 32 * splits
            stop = pointers[token + 1]
            start = pointers[token] + split * 32
            if fx.const_expr(separate_extend):
                if fx.const_expr(source == 0):
                    stride = 32 * (splits - 1)
                    start = (split == splits - 1).select(stop, start)
                else:
                    stride = 32
                    start = (split == splits - 1).select(pointers[token], stop)
            first_mask = fx.Int32(0)
            if fx.const_expr(pipeline):
                fx.gpu.barrier()
                if start < stop:
                    first_mask = gather(pool, pool_rows, indices, start, stop, tile, fx.Int32(0), thread // 32)
            results = results + [first_mask.ir_value()]
            for position, state in range(start, stop, fx.Int32(stride), init=results):
                next_mask = fx.Int32(0)
                fx.gpu.barrier()
                tile_base = fx.Int32(0)
                if fx.const_expr(pipeline):
                    live_mask = fx.Int32(state[chunks + 2])
                    tile_base = ((fx.Int32(position) - start) // stride % 2) * tile_size
                    tdm_ops.tensor_wait(0)
                    following = fx.Int32(position) + stride
                    if following < stop:
                        next_mask = gather(pool, pool_rows, indices, following, stop, tile, tile_size - tile_base, thread // 32)
                    fx.gpu.barrier()
                    if ((live_mask >> lane) & 1) == 0:
                        for item in range_constexpr(width // (8 * waves)):
                            column = (item * waves + thread // 32) * 8
                            destination = fx.add_offset(fx.get_iter(tile), tile_base + lane * pitch + column)
                            destination.store(fx.Vector.filled(8, 0.0, fx.BFloat16))
                else:
                    offset = fx.Int32(position) + lane
                    slot = indices[(offset < stop).select(offset, start)]
                    live = (offset < stop) & (slot >= 0) & (slot < pool_rows)
                    safe = live.select(slot, fx.Int32(0))
                    live_mask = validity_mask(live)
                    for item in range_constexpr(width // (8 * waves)):
                        column = (item * waves + thread // 32) * 8
                        pointer = fx.add_offset(fx.get_iter(pool), fx.Int64(safe) * width + fx.Int64(column))
                        values = pointer.load(T.vec(8, T.bf16))
                        values = live.select(values, fx.Vector.filled(8, 0.0, fx.BFloat16))
                        fx.add_offset(fx.get_iter(tile), lane * pitch + column).store(values)
                fx.gpu.barrier()
                scores = [_registers(fx.Vector.filled(8, 0.0, fx.Float32), 8, fx.Float32) for block in range_constexpr(2)]
                for step in range_constexpr(width // 32):
                    queries = query_tiles[step]
                    for block in range_constexpr(2):
                        keys = _pair(tile, tile_base + (lane % 16 + 16 * block) * pitch + half * 8 + step * 32)
                        fx.gemm(atom, scores[block], keys, queries, scores[block])
                previous = fx.Float32(state[chunks])
                peak = previous
                logits = []
                for block in range_constexpr(2):
                    vector = scores[block].load()
                    for item in range_constexpr(8):
                        valid = ((live_mask >> (block * 16 + half * 8 + item)) & 1) != 0
                        logit = valid.select(vector[item] * score_scale, fx.Float32(float('-inf')))
                        logits.append(logit)
                        peak = fx.maxnumf(peak, logit)
                peak = fx.maxnumf(peak, peak.shuffle_xor(16, 32))
                factor = fx.exp2(previous - peak) if use_exp2 else fx.exp(previous - peak)
                probabilities = []
                total = fx.Float32(0.0)
                for item in range_constexpr(16):
                    delta = logits[item] - peak
                    weight = fx.exp2(delta) if use_exp2 else fx.exp(delta)
                    total = total + weight
                    probabilities.append(weight.to(fx.BFloat16))
                total = total + total.shuffle_xor(16, 32) + factor * fx.Float32(state[chunks + 1])
                weights = _registers(fx.Vector.from_elements(probabilities, fx.BFloat16), 16, fx.BFloat16)
                updated = []
                for chunk in range_constexpr(chunks):
                    transposed = []
                    for block in range_constexpr(2):
                        address = tile_base + (block * 16 + half * 8 + lane % 8) * pitch + chunk * 16 + (lane % 16 // 8) * 8
                        pointer = fx.to_llvm_ptr(fx.add_offset(fx.get_iter(tile), address))
                        transposed.append(fx.Vector(fx.rocdl.ds_load_tr16_b128(T.vec(8, T.bf16), pointer)))
                    values = _registers(transposed[0].shuffle(transposed[1], list(range(16))), 16, fx.BFloat16)
                    accum = _registers(fx.Vector(state[chunk]) * factor, 8, fx.Float32)
                    fx.gemm(atom, accum, values, weights, accum)
                    updated.append(accum.load().ir_value())
                results = yield updated + [peak.ir_value(), total.ir_value(), next_mask.ir_value()]
            results = results[:chunks + 2]
        if fx.const_expr(splits == 1):
            inverse = fx.Float32(1.0) / fx.Float32(results[chunks + 1])
            for chunk in range_constexpr(chunks):
                normalized = fx.Vector(results[chunk]) * inverse
                fx.add_offset(fx.get_iter(output), base + chunk * 16).store(normalized.to(fx.BFloat16))
        else:
            if fx.const_expr(vector_merge):
                wave = thread // 32
                write_row = wave * 16 + lane % 16
                for phase in range_constexpr(2):
                    fx.gpu.barrier()
                    for chunk in range_constexpr(chunks // 2):
                        column = chunk * 16 + half * 8
                        address = write_row * pitch + column * 2
                        numerator = fx.Vector(results[phase * (chunks // 2) + chunk])
                        fx.add_offset(fx.get_iter(tile), address).store(numerator.bitcast(fx.BFloat16))
                    fx.gpu.barrier()
                    for local_head in range_constexpr(16):
                        read_row = wave * 16 + local_head
                        address = read_row * pitch + lane * 16
                        bits = fx.add_offset(fx.get_iter(tile), address).load(T.vec(16, T.bf16))
                        target = token * heads * splits * (width + 4) + (read_row * splits + split) * width
                        if fx.const_expr(aligned_merge):
                            target = ((token * heads + read_row) * splits + split) * width
                        offset = target + phase * (width // 2) + lane * 8
                        fx.add_offset(fx.get_iter(partials), offset).store(fx.Vector(bits).bitcast(fx.Float32))
            else:
                target = ((token * heads + head) * splits + split) * (width + 4) + half * 8
                for chunk in range_constexpr(chunks):
                    fx.add_offset(fx.get_iter(partials), target + chunk * 16).store(fx.Vector(results[chunk]))
            if half == 0:
                maximum = fx.Float32(results[chunks])
                if fx.const_expr(vector_merge):
                    stats = token * heads * splits * (width + 4) + heads * splits * width
                    offset = stats + (head * splits + split) * 4
                    if fx.const_expr(aligned_merge):
                        offset = tokens * heads * splits * width + ((token * heads + head) * splits + split) * 2
                    pair = fx.Vector.from_elements([
                        maximum / log2e if use_exp2 else maximum,
                        fx.Float32(results[chunks + 1]),
                    ], fx.Float32)
                    fx.add_offset(fx.get_iter(partials), offset).store(pair)
                else:
                    partials[token, head, split, width] = maximum / log2e if use_exp2 else maximum
                    partials[token, head, split, width + 1] = fx.Float32(results[chunks + 1])

    @flyc.jit
    def launch(
        query: fx.Tensor, prefix: fx.Tensor, prefix_ids: fx.Tensor,
        prefix_ptr: fx.Tensor, extend: fx.Tensor, extend_ids: fx.Tensor,
        extend_ptr: fx.Tensor, sink: fx.Tensor, output: fx.Tensor,
        scale: fx.Float32, tokens: fx.Int32, partials: fx.Tensor,
        prefix_rows: fx.Int32, extend_rows: fx.Int32, stream: fx.Stream,
    ):
        sparse_mla_tile(
            query, prefix, prefix_ids, prefix_ptr, extend, extend_ids, extend_ptr,
            sink, output, scale, partials, prefix_rows, extend_rows, tokens,
        ).launch(grid=(tokens, heads // (16 * waves), splits), block=(32 * waves, 1, 1), stream=stream)
        if fx.const_expr(splits > 1):
            if fx.const_expr(fast_merge):
                merge(partials, output, tokens, stream)
            else:
                merge(partials, output).launch(grid=(tokens, heads, 1), block=(merge_threads, 1, 1), stream=stream)

    return launch
