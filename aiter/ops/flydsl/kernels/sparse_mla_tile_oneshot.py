# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Single KV128 tiles with BF16 partials and FP32 softmax statistics."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import range_constexpr
from flydsl.expr.rocdl import tdm_ops
from flydsl.expr.typing import T
from flydsl._mlir.dialects import llvm as _llvm

from .mega_moe_gfx1250.tdm_gather_shim import make_tensor_gather_descriptor
from .sparse_mla_csr_wmma import _registers, _pair, _exp2
from .tensor_shim import buf_copy_atom

@flyc.jit
def stage_query_tdm(query: fx.Tensor, tile: fx.Tensor, first: fx.Int32,
                    lds_base: fx.Int32, rows: fx.Int32):
    row = fx.Int32(fx.rocdl.readfirstlane(T.i32, first))
    desc = tdm_ops.make_tensor_descriptor_2d(
        global_ptr=query, lds_memref=tile,
        global_offset=(fx.Index(row), fx.Index(0)),
        tensor_shape=(16, 512), strides=(512, 1), tile_shape=(16, 512),
        elem_bytes=2, pad_interval=512, pad_amount=8, num_warps=1,
        lds_byte_offset=fx.Index(lds_base * 2))
    tdm_ops.tensor_load_2d(desc)


@flyc.jit
def stage_output_tdm(output: fx.Tensor, tile: fx.Tensor, first: fx.Int32,
                     lds_base: fx.Int32):
    row = fx.Int32(fx.rocdl.readfirstlane(T.i32, first))
    desc = tdm_ops.make_tensor_descriptor_2d(
        global_ptr=output, lds_memref=tile,
        global_offset=(fx.Index(row), fx.Index(0)),
        tensor_shape=(16, 512), strides=(512, 1), tile_shape=(16, 512),
        elem_bytes=2, pad_interval=512, pad_amount=8, num_warps=1,
        lds_byte_offset=fx.Index(lds_base * 2), for_store=True)
    tdm_ops.tensor_store_2d(desc)
    tdm_ops.tensor_wait(0)


@flyc.jit
def stage_partials_tdm(partials: fx.Tensor, tile: fx.Tensor, first: fx.Int32,
                       split: fx.Int32, splits: fx.Int32,
                       lds_base: fx.Int32, rows: fx.Int32):
    row = fx.Int32(fx.rocdl.readfirstlane(T.i32, first))
    for group in range_constexpr(2):
        indices = [(row + group * 8 + item) * splits + split for item in range_constexpr(8)]
        desc = make_tensor_gather_descriptor(
            global_ptr=partials, lds_memref=tile, row_indices=indices,
            row_width=520, tensor_dim0=520, tensor_dim1=rows,
            stride=520, elem_bytes=2, pad_interval=0, pad_amount=0,
            index_size=32, gather_tile_dim1=8,
            lds_byte_offset=fx.Index((lds_base + group * 8 * 520) * 2))
        tdm_ops.tensor_store_gather(desc)
    tdm_ops.tensor_wait(0)


def _tree(values, maximum=False):
    while len(values) > 1:
        values = [fx.maxnumf(values[2 * i], values[2 * i + 1]) if maximum
                  else values[2 * i] + values[2 * i + 1] for i in range(len(values) // 2)]
    return values[0]


def _merge_buffer(tensor, vector):
    checked = fx.rocdl.make_buffer_tensor(tensor, max_size=False)
    return fx.Tensor(fx.make_view(fx.get_iter(checked),
        fx.make_layout((0x1FFFFFF, vector), (1, 1))))


def _merge_load(buffer, offset, vector):
    fragment = fx.make_rmem_tensor(vector, fx.BFloat16)
    fx.copy(buf_copy_atom(vector * 2, fx.BFloat16),
            fx.slice(buffer, (offset, None)), fragment)
    return fx.Vector(fragment.load())


@cache
def build_oneshot_merge(width, heads, splits, partial_bf16=True, groups=4):
    assert width == 512 and heads == 64 and 1 < splits <= 32
    assert groups in (1, 2, 4, 8)
    per_head, vector = 64, 8
    threads, stride = per_head * groups, width + (8 if partial_bf16 else 4)

    @flyc.kernel(known_block_size=(threads, 1, 1))
    def sparse_mla_oneshot_merge_buffer(partials: fx.Tensor, output: fx.Tensor):
        thread = fx.thread_idx.x
        lane = thread % 32
        head = fx.block_idx.y * groups + thread // per_head
        column = thread % per_head * vector
        record = fx.block_idx.x * heads + head
        base = record * splits * stride
        stats = _merge_buffer(partials, 4)
        values = _merge_buffer(partials, vector)
        target = _merge_buffer(output, vector)
        slot = (lane < splits).select(lane, fx.Int32(0))
        pair = _merge_load(stats, base + slot * stride + width, 4).bitcast(fx.Float32)
        peak = (lane < splits).select(pair[0], fx.Float32(float("-inf")))
        total = (lane < splits).select(pair[1], fx.Float32(0.0))
        maximum = peak
        # S5 fits in an eight-lane reduction. Only the first five lanes are
        # broadcast below; the other eight-lane groups never supply a factor.
        for offset in (4, 2, 1):
            maximum = fx.maxnumf(maximum, maximum.shuffle_xor(offset, 32))
        weight = _exp2((peak - maximum) * fx.Float32(1.4426950408889634))
        weight = (lane < splits).select(weight, fx.Float32(0.0))
        denominator = weight * total
        for offset in (4, 2, 1):
            denominator = denominator + denominator.shuffle_xor(offset, 32)
        denominator = (denominator > 0.0).select(denominator, fx.Float32(1.0))
        # Match the existing merge's native reciprocal rather than adding
        # fx division's additional reciprocal refinements.
        inverse = fx.Float32(fx.rocdl.rcp(T.f32, denominator.ir_value()))
        weight = weight * inverse
        accumulators = [fx.Vector.filled(vector, 0.0, fx.Float32) for _ in range(2)]
        for split in fx.range_constexpr(splits):
            factor = fx.Float32(fx.gpu.shuffle_idx(weight, split, 32))
            value = _merge_load(values, base + split * stride + column, vector).to(fx.Float32)
            accumulators[split % 2] = fx.fma(value, fx.Vector.filled(vector, factor, fx.Float32),
                                          accumulators[split % 2])
        fragment = fx.make_rmem_tensor(vector, fx.BFloat16)
        fragment.store((accumulators[0] + accumulators[1]).to(fx.BFloat16))
        fx.copy(buf_copy_atom(vector * 2, fx.BFloat16), fragment,
                fx.slice(target, (record * width + column, None)))

    @flyc.kernel(known_block_size=(threads, 1, 1))
    def sparse_mla_oneshot_merge(partials: fx.Tensor, output: fx.Tensor):
        thread = fx.thread_idx.x
        lane = thread % 32
        head = fx.block_idx.y * groups + thread // per_head
        column = thread % per_head * vector
        record = fx.Int64(fx.block_idx.x) * heads + fx.Int64(head)
        base = record * splits * stride
        slot = (lane < splits).select(lane, fx.Int32(0))
        address = base + fx.Int64(slot) * stride + width
        if fx.const_expr(partial_bf16):
            pair = fx.Vector(fx.add_offset(fx.get_iter(partials), address).load(T.vec(4, T.bf16))).bitcast(fx.Float32)
        else:
            pair = fx.Vector(fx.add_offset(fx.get_iter(partials), address).load(T.vec(2, T.f32)))
        peak = (lane < splits).select(pair[0], fx.Float32(float("-inf")))
        total = (lane < splits).select(pair[1], fx.Float32(0.0))
        maximum = peak
        for offset in (16, 8, 4, 2, 1):
            maximum = fx.maxnumf(maximum, maximum.shuffle_xor(offset, 32))
        weight = _exp2((peak - maximum) * fx.Float32(1.4426950408889634))
        denominator = weight * total
        for offset in (16, 8, 4, 2, 1):
            denominator = denominator + denominator.shuffle_xor(offset, 32)
        inverse = fx.Float32(fx.rocdl.rcp(T.f32, denominator.ir_value()))
        accumulators = [fx.Vector.filled(vector, 0.0, fx.Float32) for _ in range(2)]
        for split in fx.range_constexpr(splits):
            factor = fx.Float32(fx.gpu.shuffle_idx(weight, split, 32)) * inverse
            address = base + split * stride + fx.Int64(column)
            if fx.const_expr(partial_bf16):
                value = fx.Vector(fx.add_offset(fx.get_iter(partials), address).load(T.vec(vector, T.bf16))).to(fx.Float32)
            else:
                value = fx.Vector(fx.add_offset(fx.get_iter(partials), address).load(T.vec(vector, T.f32)))
            accumulators[split % 2] = fx.fma(value, fx.Vector.filled(vector, factor, fx.Float32), accumulators[split % 2])
        value = (accumulators[0] + accumulators[1]).to(fx.BFloat16)
        fx.add_offset(fx.get_iter(output), record * width + fx.Int64(column)).store(value)

    @flyc.jit
    def launch(partials: fx.Tensor, output: fx.Tensor, tokens: fx.Int32, stream: fx.Stream):
        if fx.const_expr(partial_bf16 and splits == 5 and groups == 4):
            # The real N16/32/48 S5/BF16/G4 inputs use at most
            # 48 * 64 * 5 * 520 * 2 = 15,974,400 input bytes. All offsets fit
            # signed i32; larger or other callers retain the original path.
            if (tokens == 16) | (tokens == 32) | (tokens == 48):
                sparse_mla_oneshot_merge_buffer(partials, output).launch(
                    grid=(tokens, heads // groups, 1), block=(threads, 1, 1), stream=stream)
            else:
                sparse_mla_oneshot_merge(partials, output).launch(
                    grid=(tokens, heads // groups, 1), block=(threads, 1, 1), stream=stream)
        else:
            sparse_mla_oneshot_merge(partials, output).launch(
                grid=(tokens, heads // groups, 1), block=(threads, 1, 1), stream=stream)

    return launch


@cache
def build_oneshot_sparse_mla(device, width, heads, splits=5):
    """KV128 splits with BF16 partials for accepted H64/D512 decode calls.

    Host dispatch selects N16/N32/N48 with 512 prefix and 128 extend slots
    per token. CSR row lengths remain runtime values; oversized individual
    rows take the complete bounded-register fallback below.
    """
    head_waves, kv_tile, cache_policy = 4, 128, 0
    partial_bf16, merge_groups, batch_chunks, qk_chains = True, 4, 8, 2
    schedule_mode, separate_output, query_tdm, schedule_interval = True, True, True, 0
    assert splits == 5
    assert width == 512 and heads == 64 and head_waves == 4
    assert kv_tile == 128 and 1 <= splits <= 32
    assert batch_chunks in (4, 8, 16) and qk_chains in (1, 2)
    threads, head_tile = head_waves * 32, head_waves * 16
    pitch, fallback_tile = width + 8, 64
    segment_pitch = 160 * 1024 // 2
    query_sector = 64 * 1024 // 2
    fallback_output = segment_pitch + 64 * pitch if separate_output else 64 * pitch
    fast_output = fallback_output if separate_output else 0
    elements = max(segment_pitch + 64 * pitch, fallback_output + head_tile * pitch)
    assert elements * 2 <= 320 * 1024
    stride = width + (8 if partial_bf16 else 4)
    merge = None if splits == 1 else build_oneshot_merge(width, heads, splits, partial_bf16, merge_groups)

    @fx.struct
    class Scratch:
        values: fx.Array[fx.BFloat16, elements, 16]

    @flyc.jit
    def issue(pool, pool_rows, indices, index_start, index_stop, tile, row_start):
        checked = fx.rocdl.make_buffer_tensor(indices, max_size=False)
        packed0 = fx.rocdl.s_buffer_load(fx.get_iter(checked), index_start, count=4)
        packed1 = fx.rocdl.s_buffer_load(fx.get_iter(checked), index_start + 4, count=4)
        rows = []
        for item in fx.range_constexpr(8):
            row = (packed0, packed1)[item // 4][item % 4]
            live = (index_start + item < index_stop) & (row >= 0) & (row < pool_rows)
            rows.append(live.select(row, pool_rows))
        descriptor = make_tensor_gather_descriptor(
            global_ptr=pool, lds_memref=tile, row_indices=rows,
            row_width=width, tensor_dim0=width, tensor_dim1=pool_rows,
            stride=width, elem_bytes=2, pad_interval=width, pad_amount=8,
            index_size=32, gather_tile_dim1=8,
            lds_byte_offset=fx.Index(((row_start // 64) * segment_pitch + (row_start % 64) * pitch) * 2),
        )
        tdm_ops.tensor_load_gather(descriptor, cache_policy=cache_policy)

    def make_gather(count):
        @flyc.jit
        def gather(prefix: fx.Tensor, extend: fx.Tensor, prefix_ids: fx.Tensor,
                   extend_ids: fx.Tensor, prefix_start: fx.Int32, prefix_stop: fx.Int32,
                   extend_start: fx.Int32, extend_stop: fx.Int32, position: fx.Int32,
                   tile: fx.Tensor, prefix_rows: fx.Int32, extend_rows: fx.Int32):
            wave, lane = fx.thread_idx.x // 32, fx.thread_idx.x % 32
            prefix_length = prefix_stop - prefix_start
            total = prefix_length + extend_stop - extend_start
            masks = []
            for phase in fx.range_constexpr(count // 32):
                offset = position + phase * 32 + lane
                live = fx.Int32(0) != 0
                if offset < total:
                    if offset < prefix_length:
                        row = prefix_ids[prefix_start + offset]
                        live = (row >= 0) & (row < prefix_rows)
                    else:
                        row = extend_ids[extend_start + offset - prefix_length]
                        live = (row >= 0) & (row < extend_rows)
                # FlyDSL 0.5.5 has no typed wave32 ballot helper.
                masks.append(fx.Int32(fx.rocdl.ballot(T.i32, live)))
            for group in fx.range_constexpr(count // (8 * head_waves)):
                first = fx.Int32(fx.rocdl.readfirstlane(T.i32,
                    fx.Int32(position + wave * (count // head_waves) + group * 8)))
                row_start = wave * (count // head_waves) + group * 8
                if first + 8 <= prefix_length:
                    issue(prefix, prefix_rows, prefix_ids, prefix_start + first, prefix_stop, tile, row_start)
                elif first >= prefix_length:
                    issue(extend, extend_rows, extend_ids, extend_start + first - prefix_length, extend_stop, tile, row_start)
                else:
                    # A CSR boundary may cross an eight-row TDM descriptor.
                    # Only this boundary uses typed vector loads from both pools.
                    for item in fx.range_constexpr(8 * width // (32 * 8)):
                        offset = (item * 32 + lane) * 8
                        local_row, column = offset // width, offset % width
                        logical_row = first + local_row
                        value = fx.Vector.filled(8, 0.0, fx.BFloat16)
                        if logical_row < prefix_length:
                            row = prefix_ids[prefix_start + logical_row]
                            live = (row >= 0) & (row < prefix_rows)
                            safe = live.select(row, fx.Int32(0))
                            loaded = fx.Vector(fx.add_offset(fx.get_iter(prefix), fx.Int64(safe) * width + column).load(T.vec(8, T.bf16)))
                            value = live.select(loaded, fx.Vector.filled(8, 0.0, fx.BFloat16))
                        elif logical_row < total:
                            row = extend_ids[extend_start + logical_row - prefix_length]
                            live = (row >= 0) & (row < extend_rows)
                            safe = live.select(row, fx.Int32(0))
                            loaded = fx.Vector(fx.add_offset(fx.get_iter(extend), fx.Int64(safe) * width + column).load(T.vec(8, T.bf16)))
                            value = live.select(loaded, fx.Vector.filled(8, 0.0, fx.BFloat16))
                        fx.add_offset(fx.get_iter(tile), ((row_start + local_row) // 64) * segment_pitch + ((row_start + local_row) % 64) * pitch + column).store(value)
            return masks

        return gather

    gather_fast, gather_fallback = make_gather(kv_tile), make_gather(fallback_tile)

    def scores(query, tile, base, count, atom):
        accumulators = [_registers(fx.Vector.filled(8, 0.0, fx.Float32), 8, fx.Float32)
                        for _ in range(count // 16)]
        lane, half = fx.thread_idx.x % 32, fx.thread_idx.x % 32 // 16
        for step in range(width // 32):
            q = _pair(query, base + step * 32)
            for block in range(count // 16):
                key = _pair(tile, (lane % 16 + block * 16) * pitch + half * 8 + step * 32)
                fx.gemm(atom, accumulators[block], key, q, accumulators[block])
        return accumulators

    def product(tile, probability, chunk, count, atom, initial, rotation=0):
        lane, half = fx.thread_idx.x % 32, fx.thread_idx.x % 32 // 16
        accumulator = _registers(initial, 8, fx.Float32)
        for phase in range(count // 32):
            transposed = []
            for block in range(2):
                address = (((phase // 2 + rotation) % 2) * segment_pitch + ((phase % 2) * 32 + block * 16 + half * 8 + lane % 8) * pitch) if fx.const_expr(count == 128) else (phase * 32 + block * 16 + half * 8 + lane % 8) * pitch
                address += chunk * 16 + (lane % 16 // 8) * 8
                pointer = fx.to_llvm_ptr(fx.add_offset(fx.get_iter(tile), address))
                # FlyDSL 0.5.5 has no transpose copy atom matching this WMMA
                # fragment; CDNA5 ISA section 10.9.2.
                transposed.append(fx.Vector(fx.rocdl.ds_load_tr16_b128(T.vec(8, T.bf16), pointer)))
            value = _registers(transposed[0].shuffle(transposed[1], list(range(16))), 16, fx.BFloat16)
            fx.gemm(atom, accumulator, value, probability[phase], accumulator)
        return fx.Vector(accumulator.load())

    @flyc.kernel(known_block_size=(threads, 1, 1))
    def sparse_mla_tile_oneshot(
        query: fx.Tensor, prefix: fx.Tensor, prefix_ids: fx.Tensor,
        prefix_ptr: fx.Tensor, extend: fx.Tensor, extend_ids: fx.Tensor,
        extend_ptr: fx.Tensor, sink: fx.Tensor, output: fx.Tensor,
        scale: fx.Float32, tokens: fx.Int32, partials: fx.Tensor,
        prefix_rows: fx.Int32, extend_rows: fx.Int32,
    ):
        if fx.const_expr(schedule_mode):
            # FlyDSL 0.5.5 lacks a typed HW_REG_WAVE_SCHED_MODE bit-2 setter (CDNA5 ISA 5.7.2.1).
            _llvm.inline_asm(T.i32, [], "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 2, 1), 1\ns_mov_b32 $0, 0", "=s", has_side_effects=True)
        token, split = fx.block_idx.y, fx.block_idx.z
        thread, lane = fx.thread_idx.x, fx.thread_idx.x % 32
        wave, half = thread // 32, lane // 16
        local_head = wave * 16 + lane % 16
        head = fx.block_idx.x * head_tile + local_head
        record = fx.Int64(token) * heads + fx.Int64(head)
        base = record * width + half * 8
        shared = fx.SharedAllocator().allocate(Scratch)
        tile = shared.values.peek().view(fx.make_layout(elements, 1))
        atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
        ps, pe = prefix_ptr[token], prefix_ptr[token + 1]
        es, ee = extend_ptr[token], extend_ptr[token + 1]
        total_entries = pe - ps + ee - es
        log2e = fx.Float32(1.4426950408889634)
        sink_score, score_scale = sink[head] * log2e, scale * log2e
        output_base = fx.Int32(fast_output)
        rotation = wave % 2
        if fx.const_expr(query_tdm):
            stage_query_tdm(query, tile, token * heads + wave * 16, wave * query_sector, tokens * heads)
            tdm_ops.tensor_wait(0)
        else:
            for item in fx.range_constexpr(16 * width // (32 * 8)):
                offset = (item * 32 + lane) * 8
                value = fx.add_offset(fx.get_iter(query), fx.Int64(token * heads + wave * 16) * width + offset).load(T.vec(8, T.bf16))
                address = wave * query_sector + (offset // width) * pitch + offset % width
                fx.add_offset(fx.get_iter(tile), address).store(value)
        fx.gpu.barrier()
        queries = [_pair(tile, wave * query_sector + (lane % 16) * pitch + half * 8 + step * 32)
                   for step in fx.range_constexpr(width // 32)]
        fx.gpu.barrier()
        if total_entries <= splits * kv_tile:
            position = split * kv_tile
            if position < total_entries:
                masks = gather_fast(prefix, extend, prefix_ids, extend_ids, ps, pe, es, ee,
                                    position, tile, prefix_rows, extend_rows)
                tdm_ops.tensor_wait(0)
                fx.gpu.barrier()
                needs_zero = masks[0] != -1
                for phase in fx.range_constexpr(1, kv_tile // 32):
                    needs_zero = needs_zero | (masks[phase] != -1)
                if needs_zero:
                    for phase in fx.range_constexpr(kv_tile // 32):
                        if ((masks[phase] >> lane) & 1) == 0:
                            for item in fx.range_constexpr(width // (8 * head_waves)):
                                address = (phase // 2) * segment_pitch + ((phase % 2) * 32 + lane) * pitch + (item * head_waves + wave) * 8
                                fx.add_offset(fx.get_iter(tile), address).store(fx.Vector.filled(8, 0.0, fx.BFloat16))
                    fx.gpu.barrier()
                partial_qk = [[_registers(fx.Vector.filled(8, 0.0, fx.Float32), 8, fx.Float32)
                               for block in fx.range_constexpr(8)] for chain in fx.range_constexpr(qk_chains)]
                for step in fx.range_constexpr(width // 32):
                    for block in fx.range_constexpr(8):
                        address = ((block // 4 + rotation) % 2) * segment_pitch + (block % 4 * 16 + lane % 16) * pitch + half * 8 + step * 32
                        keys = _pair(tile, address)
                        fx.gemm(atom, partial_qk[step % qk_chains][block], keys, queries[step], partial_qk[step % qk_chains][block])
                qk = []
                for block in fx.range_constexpr(8):
                    value = fx.Vector(partial_qk[0][block].load())
                    for chain in fx.range_constexpr(1, qk_chains):
                        value = value + fx.Vector(partial_qk[chain][block].load())
                    qk.append(_registers(value, 8, fx.Float32))
                if needs_zero:
                    for block in fx.range_constexpr(kv_tile // 16):
                        values = fx.Vector(qk[block].load())
                        selected_mask = (rotation == 0).select(masks[block // 2], masks[(block // 2 + 2) % 4])
                        filtered = [(((selected_mask >> ((block % 2) * 16 + half * 8 + item)) & 1) != 0)
                                    .select(values[item], fx.Float32(float("-inf"))) for item in fx.range_constexpr(8)]
                        qk[block].store(fx.Vector.from_elements(filtered, fx.Float32))
                logits = [fx.Vector(qk[block].load())[item] * score_scale
                          for block in fx.range_constexpr(kv_tile // 16) for item in fx.range_constexpr(8)]
                maximum = fx.maxnumf(sink_score, _tree(logits, maximum=True))
                maximum = fx.maxnumf(maximum, maximum.shuffle_xor(16, 32))
                weights = [_exp2(value - maximum) for value in logits]
                denominator = _tree(weights)
                denominator = denominator + denominator.shuffle_xor(16, 32)
                denominator = denominator + (split == 0).select(_exp2(sink_score - maximum), fx.Float32(0.0))
                probabilities = [_registers(fx.Vector.from_elements([weights[phase * 16 + item].to(fx.BFloat16)
                    for item in fx.range_constexpr(16)], fx.BFloat16), 16, fx.BFloat16)
                    for phase in fx.range_constexpr(kv_tile // 32)]
                inverse = fx.Float32(fx.rocdl.rcp(T.f32, denominator.ir_value())) if fx.const_expr(splits == 1) else fx.Float32(1.0)
                for group in fx.range_constexpr(width // (16 * batch_chunks)):
                    completed = [product(tile, probabilities, group * batch_chunks + item, kv_tile, atom,
                                         fx.Vector.filled(8, 0.0, fx.Float32), rotation)
                                 for item in fx.range_constexpr(batch_chunks)]
                    if fx.const_expr(not separate_output and (splits == 1 or partial_bf16)):
                        # All waves finish the live KV columns before their LDS reuse.
                        fx.gpu.barrier()
                    for item in fx.range_constexpr(batch_chunks):
                        chunk = group * batch_chunks + item
                        if fx.const_expr(splits == 1 or partial_bf16):
                            address = fast_output + local_head * pitch + half * 8 + chunk * 16
                            fx.add_offset(fx.get_iter(tile), address).store((completed[item] * inverse).to(fx.BFloat16))
                        else:
                            target = (record * splits + split) * stride + half * 8 + chunk * 16
                            fx.add_offset(fx.get_iter(partials), target).store(completed[item])
                if half == 0:
                    pair = fx.Vector.from_elements([maximum / log2e, denominator], fx.Float32).bitcast(fx.BFloat16)
                    fx.add_offset(fx.get_iter(tile), fast_output + local_head * pitch + width).store(pair)
            else:
                for item in fx.range_constexpr(head_tile * width // (threads * 8)):
                    offset = (item * threads + thread) * 8
                    address = fast_output + (offset // width) * pitch + offset % width
                    fx.add_offset(fx.get_iter(tile), address).store(fx.Vector.filled(8, 0.0, fx.BFloat16))
                if half == 0:
                    pair = fx.Vector.from_elements([sink[head], (split == 0).select(fx.Float32(1.0), fx.Float32(0.0))], fx.Float32).bitcast(fx.BFloat16)
                    fx.add_offset(fx.get_iter(tile), fast_output + local_head * pitch + width).store(pair)
                if fx.const_expr(splits > 1 and not partial_bf16):
                    for chunk in fx.range_constexpr(width // 16):
                        target = (record * splits + split) * stride + half * 8 + chunk * 16
                        fx.add_offset(fx.get_iter(partials), target).store(fx.Vector.filled(8, 0.0, fx.Float32))
        else:
            output_base = fx.Int32(fallback_output)
            initial_peak = sink_score.ir_value()
            initial_total = (split == 0).select(fx.Float32(1.0), fx.Float32(0.0)).ir_value()
            for chunk, dummy in range(fx.Int32(0), fx.Int32(width // 16), fx.Int32(1), init=[fx.Int32(0).ir_value()]):
                result = [fx.Vector.filled(8, 0.0, fx.Float32).ir_value(), initial_peak, initial_total]
                for position, state in range(fx.Int32(split * fallback_tile), total_entries,
                                             fx.Int32(splits * fallback_tile), init=result):
                    fx.gpu.barrier()
                    masks = gather_fallback(prefix, extend, prefix_ids, extend_ids, ps, pe, es, ee,
                                            fx.Int32(position), tile, prefix_rows, extend_rows)
                    tdm_ops.tensor_wait(0)
                    fx.gpu.barrier()
                    needs_zero = (masks[0] != -1) | (masks[1] != -1)
                    if needs_zero:
                        for phase in fx.range_constexpr(2):
                            if ((masks[phase] >> lane) & 1) == 0:
                                for item in fx.range_constexpr(width // (8 * head_waves)):
                                    address = (phase // 2) * segment_pitch + ((phase % 2) * 32 + lane) * pitch + (item * head_waves + wave) * 8
                                    fx.add_offset(fx.get_iter(tile), address).store(fx.Vector.filled(8, 0.0, fx.BFloat16))
                        fx.gpu.barrier()
                    qk = scores(query, tile, base, fallback_tile, atom)
                    if needs_zero:
                        for block in fx.range_constexpr(4):
                            values = fx.Vector(qk[block].load())
                            filtered = [(((masks[block // 2] >> ((block % 2) * 16 + half * 8 + item)) & 1) != 0)
                                        .select(values[item], fx.Float32(float("-inf"))) for item in fx.range_constexpr(8)]
                            qk[block].store(fx.Vector.from_elements(filtered, fx.Float32))
                    logits = [fx.Vector(qk[block].load())[item] * score_scale
                              for block in fx.range_constexpr(4) for item in fx.range_constexpr(8)]
                    maximum = fx.maxnumf(fx.Float32(state[1]), _tree(logits, maximum=True))
                    maximum = fx.maxnumf(maximum, maximum.shuffle_xor(16, 32))
                    alpha = _exp2(fx.Float32(state[1]) - maximum)
                    weights = [_exp2(value - maximum) for value in logits]
                    denominator = _tree(weights)
                    denominator = denominator + denominator.shuffle_xor(16, 32) + alpha * fx.Float32(state[2])
                    probabilities = [_registers(fx.Vector.from_elements([weights[phase * 16 + item].to(fx.BFloat16)
                        for item in fx.range_constexpr(16)], fx.BFloat16), 16, fx.BFloat16) for phase in fx.range_constexpr(2)]
                    value = product(tile, probabilities, fx.Int32(chunk), fallback_tile, atom, fx.Vector(state[0]) * alpha)
                    result = yield [value.ir_value(), maximum.ir_value(), denominator.ir_value()]
                if fx.const_expr(splits == 1 or partial_bf16):
                    inverse = fx.Float32(fx.rocdl.rcp(T.f32, fx.Float32(result[2]).ir_value())) if fx.const_expr(splits == 1) else fx.Float32(1.0)
                    address = fallback_output + local_head * pitch + half * 8 + fx.Int32(chunk) * 16
                    fx.add_offset(fx.get_iter(tile), address).store((fx.Vector(result[0]) * inverse).to(fx.BFloat16))
                else:
                    target = (record * splits + split) * stride + half * 8 + fx.Int32(chunk) * 16
                    fx.add_offset(fx.get_iter(partials), target).store(fx.Vector(result[0]))
                if half == 0:
                    pair = fx.Vector.from_elements([fx.Float32(result[1]) / log2e, fx.Float32(result[2])], fx.Float32).bitcast(fx.BFloat16)
                    fx.add_offset(fx.get_iter(tile), fallback_output + local_head * pitch + width).store(pair)
                dummy = yield [fx.Int32(0).ir_value()]
        fx.gpu.barrier()
        first_head = token * heads + fx.block_idx.x * head_tile + wave * 16
        if fx.const_expr(splits == 1):
            stage_output_tdm(output, tile, first_head, output_base + wave * 16 * pitch)
        elif fx.const_expr(partial_bf16):
            stage_partials_tdm(partials, tile, first_head, split, fx.Int32(splits),
                               output_base + wave * 16 * pitch, tokens * heads * splits)
        else:
            if half == 0:
                pair = fx.Vector(fx.add_offset(fx.get_iter(tile), output_base + local_head * pitch + width).load(T.vec(4, T.bf16)))
                target = (record * splits + split) * stride + width
                fx.add_offset(fx.get_iter(partials), target).store(pair.bitcast(fx.Float32))

    @flyc.jit
    def launch(query: fx.Tensor, prefix: fx.Tensor, prefix_ids: fx.Tensor,
               prefix_ptr: fx.Tensor, extend: fx.Tensor, extend_ids: fx.Tensor,
               extend_ptr: fx.Tensor, sink: fx.Tensor, output: fx.Tensor,
               scale: fx.Float32, tokens: fx.Int32, partials: fx.Tensor,
               prefix_rows: fx.Int32, extend_rows: fx.Int32, stream: fx.Stream):
        sparse_mla_tile_oneshot(query, prefix, prefix_ids, prefix_ptr, extend, extend_ids,
            extend_ptr, sink, output, scale, tokens, partials, prefix_rows, extend_rows).launch(
                grid=(heads // head_tile, tokens, splits), block=(threads, 1, 1), stream=stream)
        if fx.const_expr(splits > 1):
            merge(partials, output, tokens, stream)

    return launch
