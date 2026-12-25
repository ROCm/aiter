# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Plain post with raw11/72B, the main grid, and per-column input reuse.

Every thread reads its five BF16 inputs before any output store. The four
destination streams use the main packed multiply/FMA sequence and BF16 RNE.
The original kblock/store dispatch, row strides and output layout are retained.
"""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T

from .mhc_post_raw11_contract import (
    _memory_join, _native_bf16_unpack, _packed_vector_fma, _packed_vector_mul,
)
from .tensor_shim import buf_copy_store, ptr_buf_tensor


@cache
def build_post_plain_global_raw11_contract(device: int, store_nt: bool,
                                          reduce_mode: int = 0, single_stage: bool = False):
    assert reduce_mode == 0
    tile, threads, vector = 1024, 128, 8
    store_policy = 3 if store_nt else 0

    @flyc.jit
    def compute_chunk(output_buffer: fx.Tensor, x_base: fx.Pointer,
                      residual_base: fx.Pointer, hidden_size: fx.Int32,
                      chunk: fx.Int32, post_values: fx.Vector, combination_all: fx.Vector):
        column = fx.thread_idx.x * vector + chunk * tile
        hidden_packed = fx.add_offset(x_base, column).load(T.vec(vector, T.bf16))
        residual_packed = [fx.add_offset(residual_base, source * hidden_size + column)
                           .load(T.vec(vector, T.bf16)) for source in range_constexpr(4)]
        if const_expr(single_stage and not store_nt):
            hidden = _native_bf16_unpack(hidden_packed)
            inputs = [_native_bf16_unpack(value) for value in residual_packed]
        else:
            hidden = hidden_packed.to(fx.Float32)
            inputs = [value.to(fx.Float32) for value in residual_packed]
        # Keep all source reads ahead of every stream store, also when the
        # ordinary post output is the original residual tensor.
        _memory_join()
        for destination in range_constexpr(4):
            elements = []
            for pair in range_constexpr(vector // 2):
                mixed = _packed_vector_mul(fx.Vector.from_elements(
                    [hidden[2 * pair], hidden[2 * pair + 1]], fx.Float32), post_values[destination])
                for source in range_constexpr(4):
                    pair_input = fx.Vector.from_elements(
                        [inputs[source][2 * pair], inputs[source][2 * pair + 1]], fx.Float32)
                    mixed = _packed_vector_fma(pair_input, combination_all[source * 4 + destination], mixed)
                elements.extend([mixed[0], mixed[1]])
            output = fx.Vector.from_elements(elements, fx.Float32).to(
                fx.BFloat16, rounding_mode=fx.arith.RoundingMode.to_nearest_even)
            buf_copy_store(output_buffer, (destination * hidden_size + column) // vector,
                           output, fx.BFloat16, vector, cache_modifier=store_policy)

    @flyc.kernel(known_block_size=(threads, 1, 1))
    def mhc_post_plain_global_raw11_contract(
        out: fx.Pointer, x: fx.Pointer, residual: fx.Pointer,
        post_layer_mix: fx.Pointer, comb_res_mix: fx.Pointer,
        m: fx.Int32, hidden_size: fx.Int32, x_stride: fx.Int32,
        residual_stride: fx.Int32, sub_hidden_size: fx.Int32,
        pre_mix: fx.Pointer,
    ):
        row = fx.Int64(fx.Uint64(fx.block_idx.x))
        base_column = fx.Int64(fx.block_idx.y) * fx.Int64(sub_hidden_size)
        x_base = fx.add_offset(x, row * fx.Int64(x_stride) + base_column)
        residual_base = fx.add_offset(residual, row * fx.Int64(residual_stride) + base_column)
        output_base = fx.add_offset(out, row * 4 * fx.Int64(hidden_size) + base_column)
        output_buffer = ptr_buf_tensor(output_base, fx.BFloat16, unit_elems=vector)
        post_base = fx.add_offset(post_layer_mix, row * 4)
        combination_base = fx.add_offset(comb_res_mix, row * 16)
        post_values = fx.Vector.from_elements(
            [post_base[d] for d in range_constexpr(4)], fx.Float32)
        combination_all = fx.Vector.from_elements(
            [combination_base[i] for i in range_constexpr(16)], fx.Float32)
        if const_expr(single_stage):
            compute_chunk(output_buffer, x_base, residual_base, hidden_size,
                          fx.Int32(0), post_values, combination_all)
        else:
            for chunk in range(fx.Int32(0), sub_hidden_size // tile, fx.Int32(1), unroll=1):
                compute_chunk(output_buffer, x_base, residual_base, hidden_size,
                              chunk, post_values, combination_all)

    @flyc.jit
    def launch(
        out: fx.Pointer, x: fx.Pointer, residual: fx.Pointer,
        post_layer_mix: fx.Pointer, comb_res_mix: fx.Pointer,
        m: fx.Int32, hidden_size: fx.Int32, x_stride: fx.Int32,
        residual_stride: fx.Int32, sub_hidden_size: fx.Int32,
        pre_mix: fx.Pointer, stream: fx.Stream,
    ):
        mhc_post_plain_global_raw11_contract(out, x, residual, post_layer_mix, comb_res_mix,
            m, hidden_size, x_stride, residual_stride, sub_hidden_size, pre_mix).launch(
                grid=(m, hidden_size // sub_hidden_size, 1), block=(threads, 1, 1), stream=stream)

    launch.native_config = "mhc_post_kernel<BF16,4,4,1024,%s,0>" % str(bool(store_nt)).lower()
    launch.explicit_gpu_arguments = 11
    launch.explicit_kernarg_bytes = 72
    launch.reduce_mode = 0
    launch.store_nt = bool(store_nt)
    launch.lds_bytes = 0
    launch.single_stage = bool(single_stage)
    return launch
