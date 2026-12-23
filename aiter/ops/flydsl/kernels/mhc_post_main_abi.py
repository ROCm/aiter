# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Experimental main-ABI r10 cached chunks-one native scalar bases.

Only single_stage and not store_nt separates native-style scalar 64-bit row
bases from lane offsets for async inputs and mix/output pointers. The public
caller, raw11/72B, three other specializations, native BF16 unpack, packed
math/RNE, waits, barriers, runtime loops and default launch policy retain r9.
This is a local candidate for N512 observed cudagraph, with eager regression
checks still required. It has no production or performance acceptance."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm, rocdl
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_store, ptr_buf_tensor


def _memory_join():
    llvm.inline_asm(None, [], "", "~{memory}", has_side_effects=True)


@flyc.jit
def _wait_lds():
    llvm.inline_asm(None, [], "s_wait_dscnt 0", "~{memory}", has_side_effects=True)


@flyc.jit
def _native_workgroup_barrier():
    llvm.inline_asm(None, [], "s_barrier_signal -1\ns_barrier_wait -1",
                    "~{memory}", has_side_effects=True)


@flyc.jit
def _native_bf16_unpack(values: fx.Vector):
    # Match the original native low/high BF16 bit expansion. Neither inline
    # instruction performs a floating-point conversion or changes rounding.
    packed = values.bitcast(fx.Int32)
    expanded = []
    for pair in range_constexpr(4):
        word = packed[pair]
        high = fx.Int32(llvm.inline_asm(
            T.i32, [word.ir_value()], "v_and_b32 $0, 0xffff0000, $1",
            "=v,v", has_side_effects=False))
        low = fx.Int32(llvm.inline_asm(
            T.i32, [word.ir_value()], "v_lshlrev_b32 $0, 16, $1",
            "=v,v", has_side_effects=False))
        expanded.extend([low, high])
    return fx.Vector.from_elements(expanded, fx.Int32).bitcast(fx.Float32)


@flyc.jit
def _packed_scalar_mul(value: fx.Vector, coefficient: fx.Float32):
    scalar_pair = fx.Vector.from_elements([coefficient, coefficient], fx.Float32)
    return fx.Vector(llvm.inline_asm(
        T.vec(2, T.f32), [scalar_pair.ir_value(), value.ir_value()],
        "v_pk_mul_f32 $0, $1, $2 op_sel_hi:[0,1]", "=v,s,v", has_side_effects=False))


@flyc.jit
def _packed_scalar_fma(value: fx.Vector, coefficient: fx.Float32, accumulator: fx.Vector):
    scalar_pair = fx.Vector.from_elements([coefficient, coefficient], fx.Float32)
    return fx.Vector(llvm.inline_asm(
        T.vec(2, T.f32), [scalar_pair.ir_value(), value.ir_value(), accumulator.ir_value()],
        "v_pk_fma_f32 $0, $1, $2, $3 op_sel_hi:[0,1,1]", "=v,s,v,v", has_side_effects=False))


@flyc.jit
def _packed_vector_mul(value: fx.Vector, coefficient: fx.Float32):
    vector_pair = fx.Vector.from_elements([coefficient, coefficient], fx.Float32)
    return fx.Vector(llvm.inline_asm(
        T.vec(2, T.f32), [vector_pair.ir_value(), value.ir_value()],
        "v_pk_mul_f32 $0, $1, $2", "=v,v,v", has_side_effects=False))


@flyc.jit
def _packed_vector_fma(value: fx.Vector, coefficient: fx.Float32, accumulator: fx.Vector):
    vector_pair = fx.Vector.from_elements([coefficient, coefficient], fx.Float32)
    return fx.Vector(llvm.inline_asm(
        T.vec(2, T.f32), [vector_pair.ir_value(), value.ir_value(), accumulator.ir_value()],
        "v_pk_fma_f32 $0, $1, $2, $3", "=v,v,v,v", has_side_effects=False))


@cache
def build_post_main_abi(device: int, store_nt: bool, single_stage: bool = False):
    """Cache per device, native store policy and private chunks-one specialization."""
    tile, threads, vector = 1024, 128, 8
    store_policy = 3 if store_nt else 0
    banks = 1 if single_stage else 2

    @fx.struct
    class Staging:
        residual: fx.Array[fx.BFloat16, banks * 4 * tile, 16]
        hidden: fx.Array[fx.BFloat16, banks * tile, 16]

    @flyc.jit
    def issue_stage(x: fx.Pointer, residual: fx.Pointer,
                    hidden_lds: fx.Tensor, residual_lds: fx.Tensor,
                    row: fx.Int32, hidden_size: fx.Int32,
                    x_stride: fx.Int32, residual_stride: fx.Int32,
                    column: fx.Int32, slot: fx.Int32,
                    thread: fx.Int32, lane: fx.Int32, wave: fx.Int32):
        hidden_column = thread * vector
        if const_expr(single_stage and not store_nt):
            # The native row index is the zero-extended blockIdx.x. Keep its
            # stride product in the scalar base, before adding the lane offset.
            row64 = fx.Int64(fx.Uint64(row))
            x_base = fx.add_offset(x, row64 * fx.Int64(x_stride) + fx.Int64(column))
            residual_base = fx.add_offset(
                residual, row64 * fx.Int64(residual_stride) + fx.Int64(column))
            source = fx.add_offset(x_base, hidden_column)
        else:
            source = fx.add_offset(x, row * x_stride + column + hidden_column)
        target = fx.add_offset(fx.get_iter(hidden_lds), slot * tile + hidden_column)
        rocdl.global_load_async_to_lds_b128(
            source.llvm_ptr, target.llvm_ptr, 0, aux=ir.IntegerAttr.get(T.i32, 0))
        for item in range_constexpr(4):
            local = lane * vector + item * 32 * vector
            if const_expr(single_stage and not store_nt):
                source = fx.add_offset(residual_base, wave * hidden_size + local)
            else:
                source = fx.add_offset(
                    residual, row * residual_stride + wave * hidden_size + column + local)
            target = fx.add_offset(fx.get_iter(residual_lds),
                                   slot * 4 * tile + wave * tile + local)
            rocdl.global_load_async_to_lds_b128(
                source.llvm_ptr, target.llvm_ptr, 0, aux=ir.IntegerAttr.get(T.i32, 0))

    @flyc.jit
    def compute_stage(output_buffer: fx.Tensor, hidden_lds: fx.Tensor, residual_lds: fx.Tensor,
                      row: fx.Int32, hidden_size: fx.Int32, base_column: fx.Int32,
                      chunk: fx.Int32, lane: fx.Int32, wave: fx.Int32,
                      post_value: fx.Float32, combination_values: fx.Vector,
                      terminal: fx.Constexpr[bool]):
        # Both native bodies use runtime subtile loops. Only the terminal
        # body's coefficient register class changes in this revision.
        for subtile in range(fx.Int32(0), fx.Int32(4), fx.Int32(1), unroll=1):
            local_column = lane * vector + subtile * 32 * vector
            if const_expr(single_stage and not store_nt):
                hidden_values = _native_bf16_unpack(fx.add_offset(
                    fx.get_iter(hidden_lds), (chunk & 1) * tile + local_column,
                ).load(T.vec(vector, T.bf16)))
                inputs = [
                    _native_bf16_unpack(fx.add_offset(fx.get_iter(residual_lds),
                                  (chunk & 1) * 4 * tile + source * tile + local_column)
                    .load(T.vec(vector, T.bf16)))
                    for source in range_constexpr(4)
                ]
            else:
                hidden_values = fx.add_offset(
                    fx.get_iter(hidden_lds), (chunk & 1) * tile + local_column,
                ).load(T.vec(vector, T.bf16)).to(fx.Float32)
                inputs = [
                    fx.add_offset(fx.get_iter(residual_lds),
                                  (chunk & 1) * 4 * tile + source * tile + local_column)
                    .load(T.vec(vector, T.bf16)).to(fx.Float32)
                    for source in range_constexpr(4)
                ]
            result_elements = []
            for pair in range_constexpr(vector // 2):
                pair_inputs = [fx.Vector.from_elements(
                    [inputs[source][2 * pair], inputs[source][2 * pair + 1]], fx.Float32)
                    for source in range_constexpr(4)]
                pair_hidden = fx.Vector.from_elements(
                    [hidden_values[2 * pair], hidden_values[2 * pair + 1]], fx.Float32)
                if const_expr(terminal):
                    mixed_pair = _packed_vector_mul(pair_inputs[0], combination_values[0])
                    mixed_pair = _packed_vector_fma(pair_hidden, post_value, mixed_pair)
                    for source in range_constexpr(1, 4):
                        mixed_pair = _packed_vector_fma(
                            pair_inputs[source], combination_values[source], mixed_pair)
                else:
                    mixed_pair = _packed_scalar_mul(pair_inputs[0], combination_values[0])
                    mixed_pair = _packed_scalar_fma(pair_hidden, post_value, mixed_pair)
                    for source in range_constexpr(1, 4):
                        mixed_pair = _packed_scalar_fma(
                            pair_inputs[source], combination_values[source], mixed_pair)
                result_elements.extend([mixed_pair[0], mixed_pair[1]])
            mixed = fx.Vector.from_elements(result_elements, fx.Float32)
            rounded = mixed.to(fx.BFloat16, rounding_mode=fx.arith.RoundingMode.to_nearest_even)
            address = (wave * hidden_size + chunk * tile + local_column) // vector
            buf_copy_store(output_buffer, address, rounded, fx.BFloat16,
                           vector, cache_modifier=store_policy)

    @flyc.kernel(known_block_size=(threads, 1, 1))
    def mhc_post_model_main_abi(
        out: fx.Pointer, x: fx.Pointer, residual: fx.Pointer,
        post_layer_mix: fx.Pointer, comb_res_mix: fx.Pointer,
        m: fx.Int32, hidden_size: fx.Int32, x_stride: fx.Int32,
        residual_stride: fx.Int32, sub_hidden_size: fx.Int32,
        pre_mix: fx.Pointer,
    ):
        thread = fx.thread_idx.x
        lane = thread % 32
        wave = fx.Int32(fx.rocdl.wave_id())
        row = fx.block_idx.x
        base_column = fx.block_idx.y * sub_hidden_size
        chunks = sub_hidden_size // tile
        storage = fx.SharedAllocator().allocate(Staging)
        hidden_lds = storage.hidden.peek().view(fx.make_layout(banks * tile, 1))
        residual_lds = storage.residual.peek().view(fx.make_layout(banks * 4 * tile, 1))
        if const_expr(single_stage and not store_nt):
            row64 = fx.Int64(fx.Uint64(row))
            output_pointer = fx.add_offset(
                out, row64 * 4 * fx.Int64(hidden_size) + fx.Int64(base_column))
            output_buffer = ptr_buf_tensor(output_pointer, fx.BFloat16, unit_elems=vector)
            post_base = fx.add_offset(post_layer_mix, row64 * 4)
            combination_base = fx.add_offset(comb_res_mix, row64 * 16)
            post_value = post_base[wave]
            combination_values = fx.Vector.from_elements(
                [combination_base[source * 4 + wave] for source in range_constexpr(4)],
                fx.Float32)
        else:
            output_pointer = fx.add_offset(out, row * 4 * hidden_size + base_column)
            output_buffer = ptr_buf_tensor(output_pointer, fx.BFloat16, unit_elems=vector)
            post_value = post_layer_mix[row * 4 + wave]
            combination_values = fx.Vector.from_elements(
                [comb_res_mix[row * 16 + source * 4 + wave] for source in range_constexpr(4)],
                fx.Float32)
        issue_stage(x, residual, hidden_lds, residual_lds,
                    row, hidden_size, x_stride, residual_stride,
                    base_column, fx.Int32(0), thread, lane, wave)
        if const_expr(single_stage):
            fx.rocdl.s_wait_asynccnt(0)
            _memory_join()
            _native_workgroup_barrier()
            compute_stage(output_buffer, hidden_lds, residual_lds,
                          row, hidden_size, base_column, fx.Int32(0),
                          lane, wave, post_value, combination_values, True)
        else:
            for chunk in range(fx.Int32(0), chunks - 1, fx.Int32(1), unroll=1):
                issue_stage(x, residual, hidden_lds, residual_lds,
                            row, hidden_size, x_stride, residual_stride,
                            base_column + (chunk + 1) * tile, (chunk + 1) & 1,
                            thread, lane, wave)
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_wait_asynccnt(5)
                _memory_join()
                _native_workgroup_barrier()
                compute_stage(output_buffer, hidden_lds, residual_lds,
                              row, hidden_size, base_column, chunk,
                              lane, wave, post_value, combination_values, False)
                _wait_lds()
                _memory_join()
                _native_workgroup_barrier()
            fx.rocdl.s_wait_asynccnt(0)
            _memory_join()
            _native_workgroup_barrier()
            compute_stage(output_buffer, hidden_lds, residual_lds,
                          row, hidden_size, base_column, chunks - 1,
                          lane, wave, post_value, combination_values, True)

    @flyc.jit
    def launch(
        out: fx.Pointer, x: fx.Pointer, residual: fx.Pointer,
        post_layer_mix: fx.Pointer, comb_res_mix: fx.Pointer,
        m: fx.Int32, hidden_size: fx.Int32, x_stride: fx.Int32,
        residual_stride: fx.Int32, sub_hidden_size: fx.Int32,
        pre_mix: fx.Pointer, stream: fx.Stream,
    ):
        mhc_post_model_main_abi(out, x, residual, post_layer_mix, comb_res_mix,
                               m, hidden_size, x_stride, residual_stride, sub_hidden_size,
                               pre_mix).launch(
            grid=(m, hidden_size // sub_hidden_size, 1), block=(threads, 1, 1), stream=stream)

    launch.native_config = "mhc_post_kernel<BF16,4,4,1024,store_nt,0>"
    launch.explicit_kernarg_bytes = 72
    launch.store_nt = bool(store_nt)
    launch.lds_bytes = banks * 10240
    launch.single_stage = bool(single_stage)
    return launch
