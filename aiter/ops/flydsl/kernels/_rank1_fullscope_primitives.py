# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""CPU-prepared primitives recovered from the actual native MHC PS kernel.

These component kernels do not implement the complete MHC call. They preserve
the decoded native transfer descriptors and post/collapse operation order.
The persistent overlap, exact VGPR partition, WMMA D layout, gate publication
and norm output chain still require a complete port and GPU validation.
"""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm, rocdl
from flydsl.expr import range_constexpr
from flydsl.expr.rocdl import cluster
from flydsl.expr.rocdl import tdm_ops as tdm
from flydsl.expr.typing import T


PS_LDS_BYTES = 321536


def _memory_join():
    llvm.inline_asm(None, [], "", "~{memory}", has_side_effects=True)


def _wave_offset(wave, values):
    value = fx.Int32(values[0])
    for index in range_constexpr(1, 4):
        value = (wave == index).select(fx.Int32(values[index]), value)
    return value


def _address_group(global_addr, lds_addr):
    return fx.Vector.from_elements([
        fx.Int32(1), fx.Int32(lds_addr), fx.Int32(global_addr),
        fx.Int32((global_addr >> 32) & 0x1FFFFFF) | fx.Int32(-2147483648),
    ], fx.Int32).ir_value()


def _issue(groups):
    rocdl.tensor_load_to_lds(*groups, cache_policy=ir.IntegerAttr.get(T.i32, 0))


def _zero_group(width):
    return fx.Vector.filled(width, 0, fx.Int32).ir_value()


def issue_actual_ps_fn(packed, arena, split, wave):
    """Copy the scalar descriptor setup at native addresses 0x40c0--0x4144."""
    address = fx.ptrtoint(fx.get_iter(packed)) + split * 0x1E000 + wave * 0xC00
    lds_address = fx.Int32(fx.ptrtoint(fx.get_iter(arena))) + _wave_offset(
        wave, (0, 0xF000, 0x7800, 0x16800))
    group1 = fx.Vector.from_elements(
        [0, 0xC000000, 0xA0000, 0xC000000, 10, 0x3000, 0, 0], fx.Int32).ir_value()
    _issue((_address_group(address, lds_address), group1,
            _zero_group(4), _zero_group(4), _zero_group(8)))


def issue_actual_ps_residual(residual, arena, split, wave, token0, valid_rows):
    """Copy all three native iterated segments, including address-bit-7 split.

    This emits the same transfer addresses/layout. It deliberately issues all
    three segments before consuming them; the native split-phase overlap is
    not yet implemented by this component replay.
    """
    address = fx.ptrtoint(fx.get_iter(residual)) + token0 * 0xA000 + split * 0x280 + wave * 0x2800
    lds_address = fx.Int32(fx.ptrtoint(fx.get_iter(arena))) + _wave_offset(
        wave, (0x1E000, 0x39500, 0x28500, 0x43A00))
    bit7 = (fx.Int32(address) & 0x80) != 0
    widths = [bit7.select(fx.Int32(64), fx.Int32(128)), fx.Int32(128),
              bit7.select(fx.Int32(128), fx.Int32(64))]
    offsets = [fx.Int32(0), bit7.select(fx.Int32(0x80), fx.Int32(0x100)),
               bit7.select(fx.Int32(0x180), fx.Int32(0x200))]
    group2 = fx.Vector.from_elements([0, 0x148, 0x5000, (valid_rows - 1) << 16], fx.Int32).ir_value()
    for index in range_constexpr(3):
        width = widths[index]
        group1 = fx.Vector.from_elements(
            [0x90000, width << 16, 0x10000, width << 16, 1, 0x5000, 0, 0], fx.Int32).ir_value()
        _issue((_address_group(address + offsets[index], lds_address + offsets[index]),
                group1, group2, _zero_group(4), _zero_group(8)))


def native_publication_join():
    """Express native store completion + WG join + one-wave cluster signal."""
    fx.memory_fence(syncscope="cluster", ordering=fx.AtomicOrdering.Release)
    cluster.cluster_barrier()
    fx.memory_fence(syncscope="cluster", ordering=fx.AtomicOrdering.Acquire)


def native_option2_setup():
    """Reproduce native SCHED_MODE[1:0]=2; this is not disable_xdl_arb_stall."""
    llvm.call_intrinsic(None, "llvm.amdgcn.s.setreg",
                        [fx.Int32(0x81A).ir_value(), fx.Int32(0).ir_value()], [], [])


def _fragment16(pointer, address):
    first = fx.add_offset(pointer, address).load(T.vec(8, T.bf16))
    second = fx.add_offset(pointer, address + 16).load(T.vec(8, T.bf16))
    return first.shuffle(second, list(range(16)))


def native_post_collapse_vectors(inputs, hidden, post, combination, pre):
    """Native lane arithmetic; raw post squares precede BF16 rounding.

    The decoded WMMA path uses 16 BF16 per lane, arranged as two eight-value
    fragments 16 elements apart. Reduction across lanes/K/splits is outside
    this primitive and must not be inferred to be bitwise equal to ASM.
    """
    data = [value.to(fx.Float32) for value in inputs]
    hidden = hidden.to(fx.Float32)
    raw, updated = [], []
    for destination in range_constexpr(4):
        value = fx.fma(hidden, fx.Vector.filled(16, post[destination], fx.Float32),
                       fx.Vector.filled(16, 0.0, fx.Float32))
        for source in range_constexpr(4):
            value = fx.fma(data[source],
                           fx.Vector.filled(16, combination[source * 4 + destination], fx.Float32), value)
        raw.append(value)
        updated.append(value.to(fx.BFloat16, rounding_mode=fx.arith.RoundingMode.to_nearest_even))
    squares = fx.Vector.filled(16, 0.0, fx.Float32)
    folded = fx.Vector.filled(16, 0.0, fx.Float32)
    for source in range_constexpr(4):
        squares = fx.fma(raw[source], raw[source], squares)
        folded = fx.fma(updated[source].to(fx.Float32),
                        fx.Vector.filled(16, pre[source], fx.Float32), folded)
    folded = folded.to(fx.BFloat16, rounding_mode=fx.arith.RoundingMode.to_nearest_even)
    return updated, folded, squares, folded.to(fx.Float32) * folded.to(fx.Float32)


@cache
def build_descriptor_replay():
    """Actual block128/cluster16/tile64 geometry and immutable fn LDS cache."""

    @fx.struct
    class Staging:
        arena: fx.Array[fx.Uint8, PS_LDS_BYTES, 256]

    @flyc.kernel(known_block_size=(128, 1, 1))
    def mhc_ps_native_descriptor_replay(residual: fx.Tensor, packed: fx.Tensor,
                                       residual_copy: fx.Tensor, packed_copy: fx.Tensor,
                                       rows: fx.Int32):
        lane = fx.thread_idx.x % 32
        wave = fx.Int32(fx.rocdl.wave_id())
        split = fx.Int32(fx.rocdl.cluster_workgroup_id_x())
        cluster_id = fx.block_idx.x // 16
        storage = fx.SharedAllocator().allocate(Staging)
        arena = storage.arena.peek().view(fx.make_layout(PS_LDS_BYTES, 1))
        bf16 = fx.recast_iter(fx.BFloat16, fx.get_iter(arena))
        fn_offset = _wave_offset(wave, (0, 0xF000, 0x7800, 0x16800)) // 2
        res_offset = _wave_offset(wave, (0x1E000, 0x39500, 0x28500, 0x43A00)) // 2
        issue_actual_ps_fn(packed, arena, split, wave)
        for token0 in range(cluster_id * 64, rows, fx.Int32(1024), unroll=1):
            valid_rows = fx.min(rows - token0, fx.Int32(64))
            issue_actual_ps_residual(residual, arena, split, wave, token0, valid_rows)
            tdm.tensor_wait(0)
            _memory_join()
            fx.gpu.barrier()
            for chunk in range(fx.Int32(0), fx.Int32(80), fx.Int32(1), unroll=1):
                linear = lane * 8 + chunk * 256
                row, column = linear // 320, linear % 320
                if row < valid_rows:
                    value = fx.add_offset(bf16, res_offset + row * 328 + column).load(T.vec(8, T.bf16))
                    global_index = ((token0 + row) * 4 + wave) * 5120 + split * 320 + column
                    fx.add_offset(fx.get_iter(residual_copy), global_index).store(value)
            # All waves have finished reading the shared slot before next round.
            fx.gpu.barrier()
        if cluster_id == 0:
            for chunk in range(fx.Int32(0), fx.Int32(60), fx.Int32(1), unroll=1):
                linear = lane * 8 + chunk * 256
                k, offset = linear // 1536, linear % 1536
                value = fx.add_offset(bf16, fn_offset + linear).load(T.vec(8, T.bf16))
                global_index = (((split * 10 + k) * 4 + wave) * 1536 + offset)
                fx.add_offset(fx.get_iter(packed_copy), global_index).store(value)
        native_publication_join()

    @flyc.jit
    def launch(residual: fx.Tensor, packed: fx.Tensor, residual_copy: fx.Tensor,
               packed_copy: fx.Tensor, rows: fx.Int32, stream: fx.Stream):
        clusters = fx.min((rows + 63) // 64, fx.Int32(16))
        mhc_ps_native_descriptor_replay(residual, packed, residual_copy, packed_copy, rows).launch(
            grid=(clusters * 16, 1, 1), block=(128, 1, 1), cluster=(16, 1, 1), stream=stream)

    return launch


@cache
def build_numeric_components():
    """Decoded post/collapse arithmetic with diagnostic per-column square outputs."""

    @flyc.kernel(known_block_size=(128, 1, 1))
    def mhc_ps_native_post_collapse_components(residual: fx.Tensor, hidden: fx.Tensor,
                                              post: fx.Tensor, combination: fx.Tensor, pre: fx.Tensor,
                                              updated: fx.Tensor, collapsed: fx.Tensor,
                                              raw_squares: fx.Tensor, folded_squares: fx.Tensor,
                                              rows: fx.Int32):
        lane = fx.thread_idx.x % 32
        wave = fx.Int32(fx.rocdl.wave_id())
        split = fx.Int32(fx.rocdl.cluster_workgroup_id_x())
        cluster_id = fx.block_idx.x // 16
        local = wave * 16 + lane % 16
        half = lane // 16
        for token0 in range(cluster_id * 64, rows, fx.Int32(1024), unroll=1):
            row = token0 + local
            if row < rows:
                post_values = fx.add_offset(fx.get_iter(post), row * 4).load(T.vec(4, T.f32))
                combination_values = fx.add_offset(fx.get_iter(combination), row * 16).load(T.vec(16, T.f32))
                pre_values = fx.add_offset(fx.get_iter(pre), row * 4).load(T.vec(4, T.f32))
                for k in range(fx.Int32(0), fx.Int32(10), fx.Int32(1), unroll=1):
                    column = split * 320 + k * 32 + half * 8
                    data = [_fragment16(fx.get_iter(residual), (row * 4 + source) * 5120 + column)
                            for source in range_constexpr(4)]
                    hidden_values = _fragment16(fx.get_iter(hidden), row * 5120 + column)
                    new, fold, r2, x2 = native_post_collapse_vectors(
                        data, hidden_values, post_values, combination_values, pre_values)
                    for index in range_constexpr(2):
                        select = list(range(index * 8, (index + 1) * 8))
                        for destination in range_constexpr(4):
                            fx.add_offset(fx.get_iter(updated),
                                          (row * 4 + destination) * 5120 + column + index * 16).store(
                                new[destination].shuffle(new[destination], select))
                        for output, value in ((collapsed, fold), (raw_squares, r2), (folded_squares, x2)):
                            fx.add_offset(fx.get_iter(output), row * 5120 + column + index * 16).store(
                                value.shuffle(value, select))

    @flyc.jit
    def launch(residual: fx.Tensor, hidden: fx.Tensor, post: fx.Tensor, combination: fx.Tensor,
               pre: fx.Tensor, updated: fx.Tensor, collapsed: fx.Tensor,
               raw_squares: fx.Tensor, folded_squares: fx.Tensor, rows: fx.Int32, stream: fx.Stream):
        clusters = fx.min((rows + 63) // 64, fx.Int32(16))
        mhc_ps_native_post_collapse_components(
            residual, hidden, post, combination, pre, updated, collapsed,
            raw_squares, folded_squares, rows).launch(
                grid=(clusters * 16, 1, 1), block=(128, 1, 1), cluster=(16, 1, 1), stream=stream)

    return launch


@cache
def build_option2_component():
    @flyc.kernel(known_block_size=(128, 1, 1))
    def mhc_ps_native_option2_component(output: fx.Tensor):
        native_option2_setup()
        output[fx.thread_idx.x] = fx.Int32(fx.rocdl.wave_id())

    @flyc.jit
    def launch(output: fx.Tensor, stream: fx.Stream):
        mhc_ps_native_option2_component(output).launch(grid=(1, 1, 1), block=(128, 1, 1), stream=stream)

    return launch


@cache
def build_register_component(kind):
    """Probe the installed 0.5.5 experimental placement API without a patch."""
    assert kind in ("bank2", "vgpr512")
    from flydsl.expr.rocdl import experimental
    from flydsl.expr import const_expr

    @flyc.kernel(known_block_size=(128, 1, 1))
    def mhc_ps_native_register_component(source: fx.Tensor, output: fx.Tensor):
        value = source[fx.thread_idx.x]
        if const_expr(kind == "bank2"):
            placed = experimental.sched_bank(value, 2)
        else:
            placed = experimental.sched_vgpr(value, 512)
        output[fx.thread_idx.x] = fx.Float32(placed)

    @flyc.jit
    def launch(source: fx.Tensor, output: fx.Tensor, stream: fx.Stream):
        mhc_ps_native_register_component(source, output).launch(grid=(1, 1, 1), block=(128, 1, 1), stream=stream)

    return launch
