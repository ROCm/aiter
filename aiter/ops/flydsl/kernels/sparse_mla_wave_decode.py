# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Short gfx1250 decode with exact FP32 wave partials and KV multicast."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import range_constexpr
from flydsl.expr.rocdl import tdm_ops
from flydsl.expr.typing import T

from .mega_moe_gfx1250.tdm_gather_shim import make_tensor_gather_descriptor
from .sparse_mla_csr_wmma import _exp2, _pair, _registers
from .sparse_mla_tile_oneshot import _tree, stage_output_tdm, stage_query_tdm


def _wave_lds_fence():
    # FlyDSL 0.5.5 has no typed wave-local DS fence. Complete this
    # wave's KV reads before the next gather reuses its LDS slot.
    _llvm.inline_asm(
        T.i32,
        [],
        "s_wait_dscnt 0\ns_mov_b32 $0, 0",
        "=s,~{memory}",
        has_side_effects=True,
    )


@cache
def build_wave_decode_sparse_mla(device, width, heads):
    assert width == 512 and heads == 64
    pitch, head_tile, threads = (520, 16, 128)
    wave_stride = 64 * pitch
    query_base = 4 * wave_stride
    partial_base = 32 * pitch
    elements = query_base + head_tile * pitch
    assert elements * 2 <= 327680

    @fx.struct
    class Scratch:
        values: fx.Array[fx.BFloat16, elements, 16]

    @flyc.jit
    def store_local_partial(tile, address, value):
        # Preserve each FP32 bit pattern across two BF16-typed LDS rows.
        packed = value.bitcast(fx.BFloat16)
        low = packed.shuffle(packed, list(range(0, 16, 2)))
        high = packed.shuffle(packed, list(range(1, 16, 2)))
        fx.add_offset(fx.get_iter(tile), address).store(low)
        fx.add_offset(fx.get_iter(tile), address + head_tile * pitch).store(high)

    @flyc.jit
    def load_local_partial(tile, address):
        low = fx.Vector(
            fx.add_offset(fx.get_iter(tile), address).load(T.vec(8, T.bf16))
        )
        high = fx.Vector(
            fx.add_offset(fx.get_iter(tile), address + head_tile * pitch).load(
                T.vec(8, T.bf16)
            )
        )
        return low.shuffle(
            high, [item for pair in zip(range(8), range(8, 16)) for item in pair]
        ).bitcast(fx.Float32)

    @flyc.jit
    def issue(pool, pool_rows, indices, index_start, index_stop, tile, row_base):
        ids = fx.rocdl.make_buffer_tensor(indices, max_size=False)
        first = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int32(index_start)))
        packed = [
            fx.rocdl.s_buffer_load(fx.get_iter(ids), first + group * 4, count=4)
            for group in range_constexpr(2)
        ]
        rows = []
        for item in range_constexpr(8):
            row = packed[item // 4][item % 4]
            valid = (first + item < index_stop) & (row >= 0) & (row < pool_rows)
            rows.append(valid.select(row, pool_rows))
        # Cluster peers have the same token, split and CSR ids.
        # CDNA5 ISA 10.11.1 Group1[15:0] selects all four recipients.
        descriptor = make_tensor_gather_descriptor(
            global_ptr=pool,
            lds_memref=tile,
            row_indices=rows,
            row_width=width,
            tensor_dim0=width,
            tensor_dim1=pool_rows,
            stride=width,
            elem_bytes=2,
            pad_interval=width,
            pad_amount=8,
            index_size=32,
            gather_tile_dim1=8,
            workgroup_mask=15,
            lds_byte_offset=fx.Index(row_base * 2),
        )
        tdm_ops.tensor_load_gather(descriptor, cache_policy=0)

    @flyc.jit
    def gather(
        prefix,
        extend,
        prefix_ids,
        extend_ids,
        ps,
        pe,
        es,
        ee,
        position,
        tile,
        wave_base,
        prefix_rows,
        extend_rows,
    ):
        lane = fx.thread_idx.x % 32
        prefix_length = pe - ps
        total = prefix_length + ee - es
        masks = []
        for phase in range_constexpr(1):
            logical = position + phase * 32 + lane
            live = fx.Int32(0) != 0
            if logical < total:
                if logical < prefix_length:
                    row = prefix_ids[ps + logical]
                    live = (row >= 0) & (row < prefix_rows)
                else:
                    row = extend_ids[es + logical - prefix_length]
                    live = (row >= 0) & (row < extend_rows)
            # The pinned API has no typed wave32 ballot reduction.
            masks.append(fx.Int32(fx.rocdl.ballot(T.i32, live)))
        for group in range_constexpr(4):
            first = position + group * 8
            destination = wave_base + group * 8 * pitch
            if first + 8 <= prefix_length:
                issue(
                    prefix, prefix_rows, prefix_ids, ps + first, pe, tile, destination
                )
            elif first >= prefix_length:
                issue(
                    extend,
                    extend_rows,
                    extend_ids,
                    es + first - prefix_length,
                    ee,
                    tile,
                    destination,
                )
            else:
                for item in range_constexpr(8 * width // 256):
                    offset = (item * 32 + lane) * 8
                    logical, column = (first + offset // width, offset % width)
                    value = fx.Vector.filled(8, 0.0, fx.BFloat16)
                    if logical < prefix_length:
                        row = prefix_ids[ps + logical]
                        valid = (row >= 0) & (row < prefix_rows)
                        safe = valid.select(row, fx.Int32(0))
                        loaded = fx.Vector(
                            fx.add_offset(
                                fx.get_iter(prefix), fx.Int64(safe) * width + column
                            ).load(T.vec(8, T.bf16))
                        )
                        value = valid.select(
                            loaded, fx.Vector.filled(8, 0.0, fx.BFloat16)
                        )
                    elif logical < total:
                        row = extend_ids[es + logical - prefix_length]
                        valid = (row >= 0) & (row < extend_rows)
                        safe = valid.select(row, fx.Int32(0))
                        loaded = fx.Vector(
                            fx.add_offset(
                                fx.get_iter(extend), fx.Int64(safe) * width + column
                            ).load(T.vec(8, T.bf16))
                        )
                        value = valid.select(
                            loaded, fx.Vector.filled(8, 0.0, fx.BFloat16)
                        )
                    fx.add_offset(
                        fx.get_iter(tile),
                        destination + offset // width * pitch + column,
                    ).store(value)
        tdm_ops.tensor_wait(0)
        needs_zero = masks[0] != -1
        for phase in range_constexpr(1, 1):
            needs_zero = needs_zero | (masks[phase] != -1)
        if needs_zero:
            for phase in range_constexpr(1):
                if masks[phase] >> lane & 1 == 0:
                    for item in range_constexpr(width // 8):
                        address = wave_base + (phase * 32 + lane) * pitch + item * 8
                        fx.add_offset(fx.get_iter(tile), address).store(
                            fx.Vector.filled(8, 0.0, fx.BFloat16)
                        )
            _wave_lds_fence()
        return masks

    def scores(tile, wave_base, q_base, masks, atom, scale):
        lane = fx.thread_idx.x % 32
        accumulators = [
            [
                _registers(fx.Vector.filled(8, 0.0, fx.Float32), 8, fx.Float32)
                for block in range_constexpr(2)
            ]
            for chain in range_constexpr(1)
        ]
        for step in range_constexpr(width // 32):
            query = _pair(tile, q_base + step * 32)
            for block in range_constexpr(2):
                key = _pair(
                    tile,
                    wave_base
                    + (lane % 16 + block * 16) * pitch
                    + lane // 16 * 8
                    + step * 32,
                )
                fx.gemm(
                    atom,
                    accumulators[step % 1][block],
                    key,
                    query,
                    accumulators[step % 1][block],
                )
        logits = []
        for block in range_constexpr(2):
            value = fx.Vector(accumulators[0][block].load())
            for chain in range_constexpr(1, 1):
                value = value + fx.Vector(accumulators[chain][block].load())
            for item in range_constexpr(8):
                bit = block % 2 * 16 + lane // 16 * 8 + item
                live = masks[block // 2] >> bit & 1 != 0
                logits.append(
                    live.select(value[item] * scale, fx.Float32(float("-inf")))
                )
        return logits

    def product(tile, wave_base, weights, chunk, atom, initial):
        lane = fx.thread_idx.x % 32
        accumulator = _registers(initial, 8, fx.Float32)
        for phase in range_constexpr(1):
            transposed = []
            for block in range_constexpr(2):
                address = (
                    wave_base
                    + (phase * 32 + block * 16 + lane // 16 * 8 + lane % 8) * pitch
                )
                address += chunk * 16 + lane % 16 // 8 * 8
                pointer = fx.to_llvm_ptr(fx.add_offset(fx.get_iter(tile), address))
                # The 0.5.5 copy API lacks this WMMA transpose fragment;
                # CDNA5 ISA section 10.9.2 defines DS_LOAD_TR16_B128.
                transposed.append(
                    fx.Vector(fx.rocdl.ds_load_tr16_b128(T.vec(8, T.bf16), pointer))
                )
            value = _registers(
                transposed[0].shuffle(transposed[1], list(range(16))), 16, fx.BFloat16
            )
            fx.gemm(atom, accumulator, value, weights[phase], accumulator)
        return fx.Vector(accumulator.load())

    # Retain the generic sparse launch ABI's reserved partial tensor slot.
    @flyc.kernel(known_block_size=(threads, 1, 1))
    def sparse_mla_wave_decode(
        query: fx.Tensor,
        prefix: fx.Tensor,
        prefix_ids: fx.Tensor,
        prefix_ptr: fx.Tensor,
        extend: fx.Tensor,
        extend_ids: fx.Tensor,
        extend_ptr: fx.Tensor,
        sink: fx.Tensor,
        output: fx.Tensor,
        scale: fx.Float32,
        tokens: fx.Int32,
        partials: fx.Tensor,
        prefix_rows: fx.Int32,
        extend_rows: fx.Int32,
    ):
        # FlyDSL 0.5.5 has no typed HW_REG_WAVE_SCHED_MODE bit2 setter.
        _llvm.inline_asm(
            T.i32,
            [],
            "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 2, 1), 1\ns_mov_b32 $0, 0",
            "=s",
            has_side_effects=True,
        )
        token, split = fx.block_idx.y, fx.block_idx.z
        thread, lane = (fx.thread_idx.x, fx.thread_idx.x % 32)
        wave, half = (thread // 32, lane // 16)
        local_head = lane % 16
        head = fx.block_idx.x * head_tile + local_head
        shared = fx.SharedAllocator().allocate(Scratch)
        tile = shared.values.peek().view(fx.make_layout(elements, 1))
        wave_base = wave * wave_stride
        partial_row = wave_base + partial_base + local_head * pitch
        q_base = query_base + local_head * pitch + half * 8
        atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
        if wave == 0:
            stage_query_tdm(
                query,
                tile,
                token * heads + fx.block_idx.x * head_tile,
                query_base,
                tokens * heads,
            )
            tdm_ops.tensor_wait(0)
        fx.gpu.barrier()
        ps, pe = (prefix_ptr[token], prefix_ptr[token + 1])
        es, ee = (extend_ptr[token], extend_ptr[token + 1])
        total_entries = pe - ps + ee - es
        initial_position = (split * 4 + wave) * 32
        log2e = fx.Float32(1.4426950408889634)
        sink_score, score_scale = (sink[head] * log2e, scale * log2e)
        include_sink = (split == 0) & (wave == 0)
        if total_entries <= 128:
            if initial_position < total_entries:
                fast_masks = gather(
                    prefix,
                    extend,
                    prefix_ids,
                    extend_ids,
                    ps,
                    pe,
                    es,
                    ee,
                    initial_position,
                    tile,
                    wave_base,
                    prefix_rows,
                    extend_rows,
                )
                fast_logits = scores(
                    tile, wave_base, q_base, fast_masks, atom, score_scale
                )
                fast_peak = fx.maxnumf(sink_score, _tree(fast_logits, maximum=True))
                fast_peak = fx.maxnumf(fast_peak, fast_peak.shuffle_xor(16, 32))
                fast_weights = [_exp2(value - fast_peak) for value in fast_logits]
                fast_total = _tree(fast_weights)
                fast_total = (
                    fast_total
                    + fast_total.shuffle_xor(16, 32)
                    + include_sink.select(
                        _exp2(sink_score - fast_peak), fx.Float32(0.0)
                    )
                )
                fast_probabilities = [
                    _registers(
                        fx.Vector.from_elements(
                            [
                                fast_weights[phase * 16 + item].to(fx.BFloat16)
                                for item in range_constexpr(16)
                            ],
                            fx.BFloat16,
                        ),
                        16,
                        fx.BFloat16,
                    )
                    for phase in range_constexpr(1)
                ]
                for group in range_constexpr(width // 128):
                    completed = [
                        product(
                            tile,
                            wave_base,
                            fast_probabilities,
                            group * 8 + item,
                            atom,
                            fx.Vector.filled(8, 0.0, fx.Float32),
                        )
                        for item in range_constexpr(8)
                    ]
                    for item in range_constexpr(8):
                        store_local_partial(
                            tile,
                            partial_row + half * 8 + (group * 8 + item) * 16,
                            completed[item],
                        )
                if half == 0:
                    pair = fx.Vector.from_elements(
                        [fast_peak / log2e, fast_total], fx.Float32
                    ).bitcast(fx.BFloat16)
                    fx.add_offset(fx.get_iter(tile), partial_row + width).store(pair)
            else:
                for chunk in range_constexpr(width // 16):
                    store_local_partial(
                        tile,
                        partial_row + half * 8 + chunk * 16,
                        fx.Vector.filled(8, 0.0, fx.Float32),
                    )
                if half == 0:
                    pair = fx.Vector.from_elements(
                        [
                            sink[head],
                            include_sink.select(fx.Float32(1.0), fx.Float32(0.0)),
                        ],
                        fx.Float32,
                    ).bitcast(fx.BFloat16)
                    fx.add_offset(fx.get_iter(tile), partial_row + width).store(pair)
        else:
            result = [
                fx.Vector.filled(8, 0.0, fx.Float32).ir_value()
                for chunk in range_constexpr(width // 16)
            ]
            result += [
                sink_score.ir_value(),
                include_sink.select(fx.Float32(1.0), fx.Float32(0.0)).ir_value(),
            ]
            for position, state in range(
                initial_position, total_entries, fx.Int32(128), init=result
            ):
                slow_masks = gather(
                    prefix,
                    extend,
                    prefix_ids,
                    extend_ids,
                    ps,
                    pe,
                    es,
                    ee,
                    fx.Int32(position),
                    tile,
                    wave_base,
                    prefix_rows,
                    extend_rows,
                )
                slow_logits = scores(
                    tile, wave_base, q_base, slow_masks, atom, score_scale
                )
                slow_peak = fx.maxnumf(
                    fx.Float32(state[32]), _tree(slow_logits, maximum=True)
                )
                slow_peak = fx.maxnumf(slow_peak, slow_peak.shuffle_xor(16, 32))
                factor = _exp2(fx.Float32(state[32]) - slow_peak)
                slow_weights = [_exp2(value - slow_peak) for value in slow_logits]
                slow_total = _tree(slow_weights)
                slow_total = (
                    slow_total
                    + slow_total.shuffle_xor(16, 32)
                    + factor * fx.Float32(state[33])
                )
                slow_probabilities = [
                    _registers(
                        fx.Vector.from_elements(
                            [
                                slow_weights[phase * 16 + item].to(fx.BFloat16)
                                for item in range_constexpr(16)
                            ],
                            fx.BFloat16,
                        ),
                        16,
                        fx.BFloat16,
                    )
                    for phase in range_constexpr(1)
                ]
                updated = [
                    product(
                        tile,
                        wave_base,
                        slow_probabilities,
                        chunk,
                        atom,
                        fx.Vector(state[chunk]) * factor,
                    ).ir_value()
                    for chunk in range_constexpr(width // 16)
                ]
                _wave_lds_fence()
                result = yield (updated + [slow_peak.ir_value(), slow_total.ir_value()])
            for chunk in range_constexpr(width // 16):
                store_local_partial(
                    tile, partial_row + half * 8 + chunk * 16, fx.Vector(result[chunk])
                )
            if half == 0:
                pair = fx.Vector.from_elements(
                    [fx.Float32(result[32]) / log2e, fx.Float32(result[33])], fx.Float32
                ).bitcast(fx.BFloat16)
                fx.add_offset(fx.get_iter(tile), partial_row + width).store(pair)
        fx.gpu.barrier()
        peaks, totals = ([], [])
        for source_wave in range_constexpr(4):
            address = (
                source_wave * wave_stride + partial_base + local_head * pitch + width
            )
            pair = fx.Vector(
                fx.add_offset(fx.get_iter(tile), address).load(T.vec(4, T.bf16))
            ).bitcast(fx.Float32)
            peaks.append(pair[0])
            totals.append(pair[1])
        merged_peak = peaks[0]
        for source_wave in range_constexpr(1, 4):
            merged_peak = fx.maxnumf(merged_peak, peaks[source_wave])
        weights = [
            _exp2((peaks[source_wave] - merged_peak) * log2e)
            for source_wave in range_constexpr(4)
        ]
        merged_total = fx.Float32(0.0)
        for source_wave in range_constexpr(4):
            merged_total = merged_total + weights[source_wave] * totals[source_wave]
        inverse = (merged_total > 0).select(
            fx.Float32(fx.rocdl.rcp(T.f32, merged_total.ir_value())), fx.Float32(0.0)
        )
        for chunk in range_constexpr(width // 64):
            column = wave * (width // 4) + chunk * 16 + half * 8
            value = fx.Vector.filled(8, 0.0, fx.Float32)
            for source_wave in range_constexpr(4):
                address = (
                    source_wave * wave_stride
                    + partial_base
                    + local_head * pitch
                    + column
                )
                partial = load_local_partial(tile, address)
                value = fx.fma(
                    partial,
                    fx.Vector.filled(8, weights[source_wave] * inverse, fx.Float32),
                    value,
                )
            fx.add_offset(
                fx.get_iter(tile), query_base + local_head * pitch + column
            ).store(value.to(fx.BFloat16))
        fx.gpu.barrier()
        if wave == 0:
            first = token * heads + fx.block_idx.x * head_tile
            stage_output_tdm(output, tile, first, query_base)

    @flyc.jit
    def launch(
        query: fx.Tensor,
        prefix: fx.Tensor,
        prefix_ids: fx.Tensor,
        prefix_ptr: fx.Tensor,
        extend: fx.Tensor,
        extend_ids: fx.Tensor,
        extend_ptr: fx.Tensor,
        sink: fx.Tensor,
        output: fx.Tensor,
        scale: fx.Float32,
        tokens: fx.Int32,
        partials: fx.Tensor,
        prefix_rows: fx.Int32,
        extend_rows: fx.Int32,
        stream: fx.Stream,
    ):
        sparse_mla_wave_decode(
            query,
            prefix,
            prefix_ids,
            prefix_ptr,
            extend,
            extend_ids,
            extend_ptr,
            sink,
            output,
            scale,
            tokens,
            partials,
            prefix_rows,
            extend_rows,
        ).launch(
            grid=(heads // head_tile, tokens, 1),
            block=(threads, 1, 1),
            cluster=(4, 1, 1),
            stream=stream,
        )

    return launch
