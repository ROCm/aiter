# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Wide BF16 quantization to FP4/FP8 or canonical shared APRE, with ready reset."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels.quant_utils import (
    emit_cvt_scalef32_pk8_fp4_bf16,
    emit_mx_e8m0_scale,
)
from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_load as load
from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_store as store
from aiter.ops.flydsl.kernels.tensor_shim import ptr_buf_tensor as view
from aiter.utility.mx_types import MxDtypeInt, MxScaleRoundModeInt

from .quant_preshuffle import (
    _pk_max_raw,
    _pk_uint_max,
    _pk_uint_max3,
    _store_quant_apre_async,
    _typed_quant_input,
)


@flyc.jit
def _local_exponents(words, n: fx.Constexpr[int], lanes: fx.Constexpr[int]):
    absolute = [words[i] & fx.Int32(0x7FFF7FFF) for i in range_constexpr(n)]
    maximum = _pk_uint_max3(absolute[0], absolute[1], absolute[2])
    for i in range_constexpr(3, n):
        maximum = _pk_uint_max(maximum, absolute[i])
    maximum = _pk_uint_max(maximum, maximum, True)
    for shift in range_constexpr(0 if lanes == 1 else 1):
        maximum = fx.max(maximum, maximum.shuffle_xor(1, 32))
    exponent4 = (maximum - fx.Int32(0x00C10000)) >> 23
    exponent8 = (maximum - fx.Int32(0x03E10000)) >> 23
    if (maximum < fx.Int32(0x2F000000)) | (maximum >= fx.Int32(0x7F800000)):
        reference = _pk_max_raw(absolute[0], absolute[1])
        for i in range_constexpr(2, n):
            reference = _pk_max_raw(reference, absolute[i])
        if const_expr(lanes == 2):
            reference = _pk_max_raw(reference, reference.shuffle_xor(1, 32))
        reference = _pk_max_raw(reference, reference, True)
        biased, fraction = (reference >> 23) & fx.Int32(255), reference & fx.Int32(127)
        amax = (reference & fx.Int32(0xFFFF0000)).bitcast(fx.Float32)
        exponent4 = biased - fx.Int32(2) + fx.Int32(fraction > fx.Int32(64))
        if biased < fx.Int32(4):
            exponent4 = fx.Int32(emit_mx_e8m0_scale(amax, dtype=MxDtypeInt.FP4_E2M1))
        if biased == fx.Int32(255):
            exponent4 = fx.Int32(255)
        exponent8 = fx.Int32(
            emit_mx_e8m0_scale(
                fx.maxnumf(amax, fx.Float32(1e-10)),
                mode=MxScaleRoundModeInt.RoundUp,
                dtype=MxDtypeInt.FP8_E4M3,
            )
        )
    return exponent4, exponent8


def build_quant_dual_wide(*, tokens, hidden, threads=256, elements=16, prefetch=5,
                          token_capacity=None, runtime_extent=False, mask_route_k=None):
    if (
        tokens < 0
        or hidden != 5120
        or elements not in (16, 32)
        or hidden % (32 * elements * prefetch)
        or threads not in (128, 256, 512)
    ):
        raise ValueError("Unsupported wide dual-format quant shape")
    if mask_route_k is not None and (not runtime_extent or type(mask_route_k) is not int
                                         or not 1 <= mask_route_k <= 32):
        raise ValueError("Masked inference quant requires runtime width and fixed topk")
    physical_tokens = tokens if token_capacity is None else token_capacity
    padded = max(256, (tokens + 255) // 256 * 256)
    rows, parts, lanes = threads // 32, elements // 8, 32 // elements
    reset = max(16, (tokens + 511) // 512)

    @flyc.kernel(
        name=f"uniq_quant_dual_fp4fp8_w16_t{tokens}_w{threads}_p{prefetch}_reset{reset}"
             + (f"_maskk{mask_route_k}" if mask_route_k is not None else ""),
        known_block_size=(threads, 1, 1),
    )
    def kernel(
        x: fx.Pointer,
        q4: fx.Pointer,
        s4: fx.Pointer,
        q8: fx.Pointer,
        s8: fx.Pointer,
        ready: fx.Pointer,
        ids: fx.Pointer,
        execution_tokens: fx.Int32,
    ):
        tid = fx.thread_idx.x
        live_reset = fx.max(fx.Int32(16), (execution_tokens + 511) // 512) if const_expr(runtime_extent) else fx.Int32(reset)
        if fx.block_idx.x == 0:
            for part in range_constexpr((reset + threads - 1) // threads):
                index = part * threads + tid
                if index < live_reset:
                    store(view(ready, fx.Int64), index, fx.Int64(0), fx.Int64)
        lane, wave = tid % 32, tid // 32
        row = fx.block_idx.x * rows + wave
        row_valid = fx.Int32(1)
        if const_expr(mask_route_k is not None):
            # Metadata is published on this stream before quant. Read it
            # on every replay; no routing count enters a compiler key.
            row_valid = fx.Int32(0)
            if row < execution_tokens:
                row_valid = fx.Int32(load(view(ids, fx.Int32),
                    row * (mask_route_k + 1) + mask_route_k) >= 0)
        for group in range_constexpr(hidden // (32 * elements * prefetch)):
            fragments = []
            for part in range_constexpr(prefetch):
                values = []
                for packet in range_constexpr(parts):
                    col = (
                        (group * prefetch + part) * 32 * elements
                        + lane * elements
                        + packet * 8
                    )
                    if const_expr(mask_route_k is None):
                        values.append(_typed_quant_input(x, row, col, hidden, physical_tokens, execution_tokens, runtime_extent))
                    else:
                        packet_values = fx.Vector.filled(8, fx.BFloat16(0), fx.BFloat16)
                        if row_valid != 0:
                            packet_values = _typed_quant_input(x, row, col, hidden, physical_tokens, execution_tokens, runtime_extent)
                        values.append(packet_values)
                fragments.append(values)
            for part in range_constexpr(prefetch):
                col = (group * prefetch + part) * 32 * elements + lane * elements
                word_elements = []
                for packet in range_constexpr(parts):
                    value = fragments[part][packet].bitcast(fx.Int32)
                    for j in range_constexpr(4):
                        word_elements.append(value[j])
                words = fx.Vector.from_elements(word_elements, fx.Int32)
                exponent4, exponent8 = _local_exponents(words, elements // 2, lanes)
                elements4, elements8 = [], []
                for packet in range_constexpr(parts):
                    values = fragments[part][packet]
                    elements4.append(
                        fx.Int32(
                            emit_cvt_scalef32_pk8_fp4_bf16(
                                values,
                                (exponent4 << 23).bitcast(fx.Float32),
                                i32_ty=fx.Int32.ir_type,
                            )
                        )
                    )
                    # FlyDSL0.5 has no typed scaled BF16-to-FP8 atom.
                    # CDNA5 ISA15.14 p604 specifies the 128b-input/64b-output op.
                    word8 = fx.Vector(
                        fx.rocdl.cvt_scalef32_pk8_fp8_bf16(
                            T.vec(2, T.i32),
                            values.ir_value(),
                            (exponent8 << 23).bitcast(fx.Float32).ir_value(),
                        )
                    )
                    elements8.append(word8[0])
                    elements8.append(word8[1])
                packed4 = fx.Vector.from_elements(elements4, fx.Int32)
                packed8 = fx.Vector.from_elements(elements8, fx.Int32)
                if const_expr(not runtime_extent and tokens == padded) or row < (execution_tokens if const_expr(runtime_extent) else fx.Int32(tokens)):
                    store(
                        view(q4, fx.Int32, unit_elems=parts),
                        row * (hidden // elements) + col // elements,
                        packed4,
                        fx.Int32,
                        parts,
                        cache_modifier=24,
                    )
                for packet in range_constexpr(elements // 16):
                    output8_elements = []
                    for j in range_constexpr(4):
                        output8_elements.append(packed8[packet * 4 + j])
                    output8 = fx.Vector.from_elements(output8_elements, fx.Int32)
                    store(
                        view(q8, fx.Int32, unit_elems=4),
                        row * (hidden // 16) + col // 16 + packet,
                        output8,
                        fx.Int32,
                        4,
                    )
                shift = lane % (lanes * 4) // lanes * 8
                scale4, scale8 = exponent4 << shift, exponent8 << shift
                scale4 = scale4 | scale4.shuffle_xor(lanes, 32)
                scale4 = scale4 | scale4.shuffle_xor(lanes * 2, 32)
                scale8 = scale8 | scale8.shuffle_xor(lanes, 32)
                scale8 = scale8 | scale8.shuffle_xor(lanes * 2, 32)
                if lane % (lanes * 4) == 0:
                    index = row * (hidden // 128) + col // 128
                    if const_expr(not runtime_extent and tokens == padded) or row < (execution_tokens if const_expr(runtime_extent) else fx.Int32(tokens)):
                        store(view(s4), index, scale4, cache_modifier=24)
                    store(view(s8), index, scale8)

    @flyc.jit
    def run(
        x: fx.Pointer,
        q4: fx.Pointer,
        s4: fx.Pointer,
        q8: fx.Pointer,
        s8: fx.Pointer,
        ready: fx.Pointer,
        stream: fx.Stream,
    ):
        kernel(x, q4, s4, q8, s8, ready, ready, fx.Int32(tokens)).launch(
            grid=(padded // rows,), block=(threads,), stream=stream
        )


    @flyc.jit
    def run_runtime(
        x: fx.Pointer,
        q4: fx.Pointer,
        s4: fx.Pointer,
        q8: fx.Pointer,
        s8: fx.Pointer,
        ready: fx.Pointer,
        execution_tokens: fx.Int32, stream: fx.Stream,
    ):
        kernel(x, q4, s4, q8, s8, ready, ready, execution_tokens).launch(
            grid=(fx.max(fx.Int32(256), (execution_tokens + 255) // 256 * 256) // rows,), block=(threads,), stream=stream
        )

    @flyc.jit
    def run_masked(x: fx.Pointer, q4: fx.Pointer, s4: fx.Pointer,
                   q8: fx.Pointer, s8: fx.Pointer, ready: fx.Pointer,
                   ids: fx.Pointer, execution_tokens: fx.Int32, stream: fx.Stream):
        kernel(x, q4, s4, q8, s8, ready, ids, execution_tokens).launch(
            grid=(fx.max(fx.Int32(256), (execution_tokens + 255) // 256 * 256) // rows,),
            block=(threads,), stream=stream)

    run = run_masked if mask_route_k is not None else run_runtime if runtime_extent else run

    return run


def build_quant_fp4_apre_wide(*, tokens, hidden, threads=256, tile_h=3584, prefetch=7,
                              token_capacity=None, runtime_extent=False):
    if (
        tokens < 0
        or hidden != 7168
        or threads not in (256, 512)
        or hidden % tile_h
        or tile_h % (512 * prefetch)
    ):
        raise ValueError("Unsupported wide FP4 shared APRE quant profile")
    physical_tokens = tokens if token_capacity is None else token_capacity
    padded = max(256, (tokens + 255) // 256 * 256)
    tile_rows, waves, h_tiles = 16, threads // 32, hidden // tile_h
    payload_words, scale_words = tile_rows * tile_h // 8, tile_rows * tile_h // 128
    reset = max(16, (tokens + 511) // 512)

    @flyc.kernel(
        name=f"uniq_quant_wide16_apre_t{tokens}_h{tile_h}_w{threads}_p{prefetch}_reset{reset}",
        known_block_size=(threads, 1, 1),
    )
    def kernel(
        x: fx.Pointer,
        q: fx.Pointer,
        scales: fx.Pointer,
        shared_q: fx.Pointer,
        shared_scales: fx.Pointer,
        ready: fx.Pointer,
        execution_tokens: fx.Int32,
    ):
        tid = fx.thread_idx.x
        live_reset = fx.max(fx.Int32(16), (execution_tokens + 511) // 512) if const_expr(runtime_extent) else fx.Int32(reset)
        if fx.block_idx.x == 0:
            for part in range_constexpr((reset + threads - 1) // threads):
                index = part * threads + tid
                if index < live_reset:
                    store(view(ready, fx.Int64), index, fx.Int64(0), fx.Int64)
        lane, wave = tid % 32, tid // 32
        m_group, h_tile = fx.block_idx.x // h_tiles, fx.block_idx.x % h_tiles
        allocator = fx.SharedAllocator()
        qp = allocator.allocate(fx.Array[fx.Int32, payload_words]).peek()
        sp = allocator.allocate(fx.Array[fx.Int32, scale_words]).peek()
        qb = view(q, fx.Int32, unit_elems=2)
        sb, asc = view(scales), view(shared_scales)
        for row_part in range_constexpr(tile_rows // waves):
            within_row = row_part * waves + wave
            row = m_group * tile_rows + within_row
            for group in range_constexpr(tile_h // (512 * prefetch)):
                fragments = []
                for part in range_constexpr(prefetch):
                    first = (group * prefetch + part) * 512 + lane * 16
                    fragments.append(
                        [
                            _typed_quant_input(
                                x, row, h_tile * tile_h + first, hidden, physical_tokens, execution_tokens, runtime_extent
                            ),
                            _typed_quant_input(
                                x, row, h_tile * tile_h + first + 8, hidden, physical_tokens, execution_tokens, runtime_extent
                            ),
                        ]
                    )
                exponents = []
                for part in range_constexpr(prefetch):
                    within_col = (group * prefetch + part) * 512 + lane * 16
                    col = h_tile * tile_h + within_col
                    word_elements = []
                    for packet in range_constexpr(2):
                        packed_bf16 = fragments[part][packet].bitcast(fx.Int32)
                        for element in range_constexpr(4):
                            word_elements.append(packed_bf16[element])
                    words = fx.Vector.from_elements(word_elements, fx.Int32)
                    exponent, _unused_fp8 = _local_exponents(words, 8, 2)
                    exponents.append(exponent)
                    output_words = []
                    for packet in range_constexpr(2):
                        word = fx.Int32(
                            emit_cvt_scalef32_pk8_fp4_bf16(
                                fragments[part][packet],
                                (exponent << 23).bitcast(fx.Float32),
                                i32_ty=fx.Int32.ir_type,
                            )
                        )
                        output_words.append(word)
                        packet_col = within_col + packet * 8
                        logical = (
                            (within_row // 16 * (tile_h // 32) + packet_col // 32) * 16
                            + within_row % 16
                        ) * 4 + packet_col % 32 // 8
                        logical = logical ^ (((logical >> 6) & 7) << 2)
                        fx.ptr_store(word, qp.ptr + logical)
                    packed = fx.Vector.from_elements(output_words, fx.Int32)
                    if const_expr(not runtime_extent and tokens == padded) or row < (execution_tokens if const_expr(runtime_extent) else fx.Int32(tokens)):
                        store(
                            qb,
                            row * (hidden // 16) + col // 16,
                            packed,
                            fx.Int32,
                            2,
                            cache_modifier=24,
                        )
                packed_scales = []
                for part in range_constexpr(prefetch):
                    exponent = exponents[part] << (lane % 8 // 2 * 8)
                    exponent = exponent | exponent.shuffle_xor(2, 32)
                    exponent = exponent | exponent.shuffle_xor(4, 32)
                    packed_scales.append(exponent)
                if lane % 8 == 0:
                    for part in range_constexpr(prefetch):
                        within_col = (group * prefetch + part) * 512 + lane * 16
                        fx.ptr_store(
                            packed_scales[part],
                            sp.ptr + within_col // 128 * tile_rows + within_row,
                        )
        # The accepted LDS layout, WG join, XACK and ASYNC completion are unchanged.
        fx.rocdl.s_wait_dscnt(0)
        fx.rocdl.s_barrier_signal(-1)
        fx.rocdl.s_barrier_wait(0xFFFF)
        for part in range_constexpr((scale_words + threads - 1) // threads):
            scale_unit = part * threads + tid
            if scale_unit < scale_words:
                scale_row, scale_column = scale_unit // (tile_h // 128), scale_unit % (
                    tile_h // 128
                )
                value = fx.Int32(sp.ptr[scale_column * tile_rows + scale_row])
                row = m_group * tile_rows + scale_row
                if const_expr(not runtime_extent and tokens == padded) or row < (execution_tokens if const_expr(runtime_extent) else fx.Int32(tokens)):
                    store(
                        sb,
                        row * (hidden // 128) + h_tile * (tile_h // 128) + scale_column,
                        value,
                        cache_modifier=24,
                    )
        for part in range_constexpr((scale_words + threads - 1) // threads):
            word_index = part * threads + tid
            if word_index < scale_words:
                k128, within_row = word_index // tile_rows, word_index % tile_rows
                row = m_group * tile_rows + within_row
                offset = (
                    row // 128 * (hidden // 128) + h_tile * (tile_h // 128) + k128
                ) * 128 + row % 128
                store(asc, offset, fx.Int32(sp.ptr[word_index]))
        apre_base = (m_group * (hidden // 32) + h_tile * (tile_h // 32)) * 16 * 4
        _store_quant_apre_async(
            qp.ptr, shared_q, apre_base, payload_words // 4, threads, 1
        )
        fx.rocdl.s_wait_asynccnt(0)

    @flyc.jit
    def run(
        x: fx.Pointer,
        q: fx.Pointer,
        scales: fx.Pointer,
        shared_q: fx.Pointer,
        shared_scales: fx.Pointer,
        ready: fx.Pointer,
        stream: fx.Stream,
    ):
        kernel(x, q, scales, shared_q, shared_scales, ready, fx.Int32(tokens)).launch(
            grid=(padded // tile_rows * h_tiles,), block=(threads,), stream=stream
        )


    @flyc.jit
    def run_runtime(
        x: fx.Pointer,
        q: fx.Pointer,
        scales: fx.Pointer,
        shared_q: fx.Pointer,
        shared_scales: fx.Pointer,
        ready: fx.Pointer,
        execution_tokens: fx.Int32, stream: fx.Stream,
    ):
        kernel(x, q, scales, shared_q, shared_scales, ready, execution_tokens).launch(
            grid=(fx.max(fx.Int32(256), (execution_tokens + 255) // 256 * 256) // tile_rows * h_tiles,), block=(threads,), stream=stream
        )

    run = run_runtime if runtime_extent else run

    run.compile_hints["llvm_options"] = {"amdgpu-sched-strategy": "max-ilp"}
    return run
