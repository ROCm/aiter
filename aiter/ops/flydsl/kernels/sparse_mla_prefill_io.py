# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Contiguous Q/O TDM with compensated probabilities for large prefill logits."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import range_constexpr
from flydsl.expr.rocdl import tdm_ops
from flydsl.expr.typing import T

from .mega_moe_gfx1250.tdm_gather_shim import make_tensor_gather_descriptor
from .sparse_mla_tile import _pair, _prefill_exp2, _registers
from .sparse_mla_tile_oneshot import stage_output_tdm, stage_query_tdm


@cache
def build_prefill_io_sparse_mla(device, width=512, heads=64):
    waves, splits, qk_chains, precise_mode = 4, 1, 1, 2
    kv_tile = 64
    cache_policy, schedule_mode, query_tdm = 1, True, True
    assert precise_mode in (0, 1, 2)
    assert width == 512 and heads == 64 and waves == 4 and splits == 1 and kv_tile == 64
    assert qk_chains in (1, 2)
    pitch = width + 8
    tile_size = pitch * kv_tile
    query_base = tile_size * 1
    query_width = 512
    query_pitch = query_width + 8
    elements = query_base + 16 * waves * query_pitch
    chunks = width // 16
    masks = kv_tile // 32
    score_blocks = kv_tile // 16

    @fx.struct
    class Scratch:
        values: fx.Array[fx.BFloat16, elements, 16]

    def gather(pool, pool_rows, indices, position, stop, tile, tile_base, wave):
        live_masks = []
        for phase in range_constexpr(masks):
            first_row = wave * 8
            index = position + phase * 32 + fx.thread_idx.x % 32
            row = indices[(index < stop).select(index, position)]
            in_pool = (row >= 0) & (row < pool_rows)
            live = (index < stop) & in_pool
            buffer_ids = fx.rocdl.make_buffer_tensor(indices, max_size=False)
            uniform_offset = fx.Int32(
                fx.rocdl.readfirstlane(
                    T.i32, fx.Int32(position + phase * 32 + first_row)
                )
            )
            packed0 = fx.rocdl.s_buffer_load(
                fx.get_iter(buffer_ids), uniform_offset, count=4
            )
            packed1 = fx.rocdl.s_buffer_load(
                fx.get_iter(buffer_ids), uniform_offset + 4, count=4
            )
            rows = []
            for item in range_constexpr(8):
                slot = (packed0, packed1)[item // 4][item % 4]
                valid = (
                    (uniform_offset + item < stop) & (slot >= 0) & (slot < pool_rows)
                )
                rows.append(valid.select(slot, pool_rows))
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
                lds_byte_offset=fx.Index(
                    (tile_base + (phase * 32 + first_row) * pitch) * 2
                ),
            )
            tdm_ops.tensor_load_gather(descriptor, cache_policy=cache_policy)
            # FlyDSL 0.5.5 has no typed wave32 ballot in fx.gpu.
            live_masks.append(fx.Int32(fx.rocdl.ballot(T.i32, live)))
        return live_masks

    def product_updates(
        tile, tile_base, weight_tiles, residuals, scaled, atom, precise
    ):
        lane = fx.thread_idx.x % 32
        half = lane // 16
        updated = []
        for chunk in range_constexpr(chunks):
            accum = _registers(fx.Vector(scaled[chunk]), 8, fx.Float32)
            for phase in range_constexpr(masks):
                transposed = []
                for block in range_constexpr(2):
                    address = (
                        tile_base
                        + (phase * 32 + block * 16 + half * 8 + lane % 8) * pitch
                        + chunk * 16
                        + (lane % 16 // 8) * 8
                    )
                    pointer = fx.to_llvm_ptr(fx.add_offset(fx.get_iter(tile), address))
                    # FlyDSL 0.5.5 has no transpose copy atom matching
                    # this WMMA fragment; CDNA5 ISA section 10.9.2.
                    transposed.append(
                        fx.Vector(fx.rocdl.ds_load_tr16_b128(T.vec(8, T.bf16), pointer))
                    )
                values = _registers(
                    transposed[0].shuffle(transposed[1], list(range(16))),
                    16,
                    fx.BFloat16,
                )
                fx.gemm(atom, accum, values, weight_tiles[phase], accum)
                if fx.const_expr(precise):
                    correction = _registers(
                        fx.Vector(residuals[phase]), 16, fx.BFloat16
                    )
                    fx.gemm(atom, accum, values, correction, accum)
            updated.append(accum.load().ir_value())
        return updated

    @flyc.kernel(known_block_size=(32 * waves, 1, 1))
    def sparse_mla_tile_prefill_kv64(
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
        partials: fx.Tensor,
        prefix_rows: fx.Int32,
        extend_rows: fx.Int32,
        tokens: fx.Int32,
    ):
        if fx.const_expr(schedule_mode):
            # FlyDSL 0.5.5 has no typed HW_REG_WAVE_SCHED_MODE bit2 setter;
            # this mode is already used by the production CSR WMMA kernel.
            _llvm.inline_asm(
                T.i32,
                [],
                "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 2, 1), 1\ns_mov_b32 $0, 0",
                "=s",
                has_side_effects=True,
            )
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
        # Q is contiguous. Stage it coalesced, then preload the WMMA fragments.
        if fx.const_expr(query_tdm):
            stage_query_tdm(
                query,
                tile,
                token * heads + (thread // 32) * 16,
                query_base + (thread // 32) * 16 * query_pitch,
                tokens * heads,
            )
            tdm_ops.tensor_wait(0)
        else:
            for item in range_constexpr(16 * waves * width // (32 * waves * 8)):
                offset = (item * (32 * waves) + thread) * 8
                target = (
                    token * heads + fx.block_idx.y * (16 * waves)
                ) * width + offset
                if offset % width < query_width:
                    value = fx.add_offset(fx.get_iter(query), target).load(
                        T.vec(8, T.bf16)
                    )
                    padded_offset = (offset // width) * query_pitch + offset % width
                    fx.add_offset(fx.get_iter(tile), query_base + padded_offset).store(
                        value
                    )
        fx.gpu.barrier()
        local_head = (thread // 32) * 16 + lane % 16
        query_tail_tiles = [
            _pair(query, base + step * 32)
            for step in range_constexpr(query_width // 32, width // 32)
        ]
        results = [
            fx.Vector.filled(8, 0.0, fx.Float32).ir_value()
            for chunk in range_constexpr(chunks)
        ]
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
            fx.gpu.barrier()
            for position, state in range(start, stop, fx.Int32(stride), init=results):
                tile_base = fx.Int32(0)
                fx.gpu.barrier()
                live_masks = gather(
                    pool,
                    pool_rows,
                    indices,
                    fx.Int32(position),
                    stop,
                    tile,
                    tile_base,
                    thread // 32,
                )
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
                                address = (
                                    tile_base + (phase * 32 + lane) * pitch + column
                                )
                                fx.add_offset(fx.get_iter(tile), address).store(
                                    fx.Vector.filled(8, 0.0, fx.BFloat16)
                                )
                    fx.gpu.barrier()
                qk_partials = [
                    [
                        _registers(fx.Vector.filled(8, 0.0, fx.Float32), 8, fx.Float32)
                        for block in range_constexpr(score_blocks)
                    ]
                    for chain in range_constexpr(qk_chains)
                ]
                for group in range_constexpr(width // (32 * 2)):
                    queries = []
                    for part in range_constexpr(2):
                        if fx.const_expr((group * 2 + part) * 32 < query_width):
                            queries.append(
                                _pair(
                                    tile,
                                    query_base
                                    + local_head * query_pitch
                                    + half * 8
                                    + (group * 2 + part) * 32,
                                )
                            )
                        else:
                            queries.append(
                                query_tail_tiles[group * 2 + part - query_width // 32]
                            )
                    keys = [
                        [
                            _pair(
                                tile,
                                tile_base
                                + (lane % 16 + block * 16) * pitch
                                + half * 8
                                + (group * 2 + part) * 32,
                            )
                            for block in range_constexpr(score_blocks)
                        ]
                        for part in range_constexpr(2)
                    ]
                    for part in range_constexpr(2):
                        for block in range_constexpr(score_blocks):
                            fx.gemm(
                                atom,
                                qk_partials[part % qk_chains][block],
                                keys[part][block],
                                queries[part],
                                qk_partials[part % qk_chains][block],
                            )
                scores = []
                for block in range_constexpr(score_blocks):
                    value = fx.Vector(qk_partials[0][block].load())
                    for chain in range_constexpr(1, qk_chains):
                        value = value + fx.Vector(qk_partials[chain][block].load())
                    scores.append(_registers(value, 8, fx.Float32))
                for block in range_constexpr(score_blocks):
                    scores[block].store(fx.Vector(scores[block].load()) * score_scale)
                if needs_zero:
                    for block in range_constexpr(score_blocks):
                        values = fx.Vector(scores[block].load())
                        filtered = [
                            (
                                (
                                    (
                                        live_masks[block // 2]
                                        >> ((block % 2) * 16 + half * 8 + item)
                                    )
                                    & 1
                                )
                                != 0
                            ).select(values[item], fx.Float32(float("-inf")))
                            for item in range_constexpr(8)
                        ]
                        scores[block].store(
                            fx.Vector.from_elements(filtered, fx.Float32)
                        )
                previous = fx.Float32(state[chunks])
                peak = previous
                logits = [
                    fx.Vector(scores[block].load())[item]
                    for block in range_constexpr(score_blocks)
                    for item in range_constexpr(8)
                ]
                maxima = logits
                for level in range_constexpr(5):
                    maxima = [
                        fx.maxnumf(maxima[2 * item], maxima[2 * item + 1])
                        for item in range_constexpr(32 >> (level + 1))
                    ]
                peak = fx.maxnumf(previous, maxima[0])
                peak = fx.maxnumf(peak, peak.shuffle_xor(16, 32))
                # Keep a bounded reference exponent; only large increases rescale FP32 O.
                # FlyDSL 0.5.5 has no typed wave32 ballot helper.
                needs_rescale = (
                    fx.Int32(fx.rocdl.ballot(T.i32, peak - previous > 8.0)) != 0
                )
                peak = needs_rescale.select(peak, previous)
                factor = _prefill_exp2(previous - peak)
                probabilities = []
                fp32_weights = []
                for item in range_constexpr(kv_tile // 2):
                    weight = _prefill_exp2(logits[item] - peak)
                    fp32_weights.append(weight)
                    probabilities.append(weight.to(fx.BFloat16))
                sums = fp32_weights
                for level in range_constexpr(5):
                    sums = [
                        sums[2 * item] + sums[2 * item + 1]
                        for item in range_constexpr(32 >> (level + 1))
                    ]
                total = sums[0]
                total = (
                    total
                    + total.shuffle_xor(16, 32)
                    + factor * fx.Float32(state[chunks + 1])
                )
                weight_tiles = [
                    _registers(
                        fx.Vector.from_elements(
                            probabilities[phase * 16 : (phase + 1) * 16], fx.BFloat16
                        ),
                        16,
                        fx.BFloat16,
                    )
                    for phase in range_constexpr(masks)
                ]
                scaled = [state[chunk] for chunk in range_constexpr(chunks)]
                if needs_rescale:
                    scaled = [
                        (fx.Vector(state[chunk]) * factor).ir_value()
                        for chunk in range_constexpr(chunks)
                    ]
                residuals = [
                    fx.Vector.filled(16, 0.0, fx.BFloat16).ir_value()
                    for phase in range_constexpr(masks)
                ]
                if fx.const_expr(precise_mode == 0):
                    updated = product_updates(
                        tile, tile_base, weight_tiles, residuals, scaled, atom, False
                    )
                else:
                    if fx.const_expr(precise_mode == 1):
                        needs_precision = fx.Int32(1) != 0
                    else:
                        # Compensate BF16 probabilities when large scores amplify
                        # cancellation in P*V. The ordinary low-score path keeps
                        # its original single WMMA product.
                        needs_precision = (
                            fx.Int32(fx.rocdl.ballot(T.i32, peak > 8.0)) != 0
                        )
                    updated = list(scaled)
                    if needs_precision:
                        residuals = [
                            fx.Vector.from_elements(
                                [
                                    (
                                        fp32_weights[phase * 16 + item]
                                        - probabilities[phase * 16 + item].to(
                                            fx.Float32
                                        )
                                    ).to(fx.BFloat16)
                                    for item in range_constexpr(16)
                                ],
                                fx.BFloat16,
                            ).ir_value()
                            for phase in range_constexpr(masks)
                        ]
                        updated = product_updates(
                            tile, tile_base, weight_tiles, residuals, scaled, atom, True
                        )
                    else:
                        updated = product_updates(
                            tile,
                            tile_base,
                            weight_tiles,
                            residuals,
                            scaled,
                            atom,
                            False,
                        )
                results = yield updated + [peak.ir_value(), total.ir_value()]
            results = results[: chunks + 2]
        inverse = fx.Float32(fx.rocdl.rcp(T.f32, fx.Float32(results[chunks + 1])))
        # KV is dead here; reuse its LDS allocation to coalesce output stores.
        fx.gpu.barrier()
        local_head = (thread // 32) * 16 + lane % 16
        for chunk in range_constexpr(chunks):
            normalized = (fx.Vector(results[chunk]) * inverse).to(fx.BFloat16)
            address = local_head * pitch + half * 8 + chunk * 16
            fx.add_offset(fx.get_iter(tile), address).store(normalized)
        fx.gpu.barrier()
        stage_output_tdm(
            output,
            tile,
            token * heads + fx.block_idx.y * (16 * waves) + (thread // 32) * 16,
            (thread // 32) * 16 * pitch,
        )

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
        sparse_mla_tile_prefill_kv64(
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
            partials,
            prefix_rows,
            extend_rows,
            tokens,
        ).launch(
            grid=(tokens, heads // (16 * waves), splits),
            block=(32 * waves, 1, 1),
            stream=stream,
        )

    return launch
