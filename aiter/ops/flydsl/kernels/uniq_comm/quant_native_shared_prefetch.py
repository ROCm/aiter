# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Masked dual quant with readonly native-shared weight prefetch."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels.quant_utils import emit_cvt_scalef32_pk8_fp4_bf16
from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_load as load
from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_store as store
from aiter.ops.flydsl.kernels.tensor_shim import ptr_buf_tensor as view
from .quant_preshuffle import _typed_quant_input


from .quant_ep4_tuned import _local_exponents


@flyc.jit
def _prefetch_native_weight(pointer: fx.Pointer, linear: fx.Int32,
                            byte_size: fx.Constexpr[int]):
    # No typed data-prefetch atom exists in FlyDSL0.5.3. CDNA5 ISA10.5:
    # scope SE brings a cache line into GL2; it is not a completion fence.
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import rocdl as rocdl_dialect, llvm as llvm_dialect
    from aiter.ops.flydsl.kernels.tensor_shim import buf_base_i64
    if linear < byte_size // 128:
        address = llvm_dialect.IntToPtrOp(
            llvm_dialect.PointerType.get(address_space=1),
            (buf_base_i64(pointer) + fx.Int64(linear) * 128).ir_value(),
        ).result
        rocdl_dialect.global_prefetch(
            address, cache_policy=ir.IntegerAttr.get(fx.Int32.ir_type, 17))


def build_quant_dual_wide_prefetch(*, tokens, hidden, threads=256, elements=16, prefetch=5,
                          token_capacity=None, runtime_extent=False, mask_route_k=None,
                          weight_prefetch=0):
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
    if weight_prefetch not in (1, 2) or mask_route_k is None:
        raise ValueError("Weight prefetch requires masked native inference quant")
    physical_tokens = tokens if token_capacity is None else token_capacity
    padded = max(256, (tokens + 255) // 256 * 256)
    rows, parts, lanes = threads // 32, elements // 8, 32 // elements
    reset = max(16, (tokens + 511) // 512)

    @flyc.kernel(
        name=f"uniq_quant_dual_fp4fp8_w16_t{tokens}_w{threads}_p{prefetch}_reset{reset}"
             + (f"_maskk{mask_route_k}" if mask_route_k is not None else "")
             + (f"_wpf{weight_prefetch}" if weight_prefetch else ""),
        known_block_size=(threads, 1, 1),
    )
    def kernel(
        x: fx.Pointer,
        q4: fx.Pointer,
        s4: fx.Pointer,
        q8: fx.Pointer,
        s8: fx.Pointer,
        ready: fx.Pointer,
        sw1: fx.Pointer, sw2: fx.Pointer,
        ss1: fx.Pointer, ss2: fx.Pointer,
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
        if const_expr(weight_prefetch != 0):
            # Startup uses null placeholders. An empty rank never
            # issues a request through any native-weight pointer.
            if execution_tokens > 0:
                linear = fx.block_idx.x * threads + tid
                _prefetch_native_weight(sw2, linear, 5120 * 2304)
                _prefetch_native_weight(ss2, linear, 5120 * 2304 // 32)
                if const_expr(weight_prefetch == 2):
                    _prefetch_native_weight(sw1, linear, 2 * 5120 * 2304)
                    _prefetch_native_weight(ss1, linear, 2 * 5120 * 2304 // 32)
                    total_threads = fx.max(fx.Int32(256), (execution_tokens + 255) // 256 * 256) * 32
                    _prefetch_native_weight(sw1, linear + total_threads, 2 * 5120 * 2304)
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
    def run_weights(x: fx.Pointer, q4: fx.Pointer, s4: fx.Pointer,
                    q8: fx.Pointer, s8: fx.Pointer, ready: fx.Pointer,
                    sw1: fx.Pointer, sw2: fx.Pointer, ss1: fx.Pointer, ss2: fx.Pointer,
                    ids: fx.Pointer, execution_tokens: fx.Int32, stream: fx.Stream):
        kernel(x, q4, s4, q8, s8, ready, sw1, sw2, ss1, ss2, ids, execution_tokens).launch(
            grid=(fx.max(fx.Int32(256), (execution_tokens + 255) // 256 * 256) // rows,),
            block=(threads,), stream=stream)

    run_weights.weights_prefetch = True
    return run_weights
