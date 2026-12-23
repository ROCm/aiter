# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""CPU draft of the actual PS activation-A/packed-B/projection stage.

This is a diagnostic projection component, not a complete mega_mhc port.
It consumes BF16 residuals without post-mix and writes only the 24 projections;
reserved fields are zero for diagnostics. Complete square/collapse/gate/norm
chains and native split-phase overlap remain outside this draft.
"""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm, rocdl
from flydsl.expr import range_constexpr
from flydsl.expr.rocdl import experimental
from flydsl.expr.rocdl import tdm_ops as tdm
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels._rank1_fullscope_primitives import (
    PS_LDS_BYTES,
    _memory_join,
    _wave_offset,
    issue_actual_ps_fn,
    issue_actual_ps_residual,
    native_option2_setup,
)


def _fragment16(pointer, address, second_offset):
    first = fx.add_offset(pointer, address).load(T.vec(8, T.bf16))
    second = fx.add_offset(pointer, address + second_offset).load(T.vec(8, T.bf16))
    return first.shuffle(second, list(range(16)))


def _place(value, first):
    return fx.Vector(experimental.sched_vgpr(value, first))


def _wait_lds():
    llvm.inline_asm(None, [], "s_wait_dscnt 0", "~{memory}", has_side_effects=True)


def load_native_ps_ab(arena, source, wave, lane, k, group):
    """Native BF16 A/B layout; the source is selected by wave parity."""
    bf16 = fx.recast_iter(fx.BFloat16, fx.get_iter(arena))
    local_row = wave * 16 + lane % 16
    a_address = (_wave_offset(source, (0x1E000, 0x39500, 0x28500, 0x43A00)) // 2
                 + local_row * 328 + k * 32 + (lane // 16) * 8)
    b_address = _wave_offset(source, (0, 0xF000, 0x7800, 0x16800)) // 2 + k * 1536 + lane * 8
    # Native first-K consumers use separate simultaneous A/B cache ranges.
    # Reusing the group0 tuple across four sources creates conflicting live
    # requests when the compiler moves independent WMMA and LDS work.
    a_register = (320, 336, 328, 344)[group]
    b_register = (0, 48, 24, 72)[group]
    a = _place(_fragment16(bf16, a_address, 16), a_register)
    b_hi = _place(_fragment16(bf16, b_address, 256), b_register)
    b_lo = _place(_fragment16(bf16, b_address + 512, 256), b_register + 8)
    b_tail = _place(_fragment16(bf16, b_address + 1024, 256), b_register + 16)
    return a, b_hi, b_lo, b_tail


def native_ps_three_wmma(a, b_hi, b_lo, b_tail, c_main, c_tail):
    """Preserve activation A, hi/tail/lo order, and physical C/D ranges."""
    c_main = _place(fx.Vector(rocdl.wmma_f32_16x16x32_bf16_(
        T.vec(8, T.f32), a.ir_value(), b_hi.ir_value(), c_main.ir_value())), 456)
    c_tail = _place(fx.Vector(rocdl.wmma_f32_16x16x32_bf16_(
        T.vec(8, T.f32), a.ir_value(), b_tail.ir_value(), c_tail.ir_value())), 464)
    c_main = _place(fx.Vector(rocdl.wmma_f32_16x16x32_bf16_(
        T.vec(8, T.f32), a.ir_value(), b_lo.ir_value(), c_main.ir_value())), 456)
    return c_main, c_tail


def native_ps_tail_merge(c_tail):
    """Native row_xmask:8 keeps the token half and pairs hi/lo tail columns."""
    # Use the installed typed ROCDL DPP op, not a generic low-VGPR asm
    # constraint. ISA Table106 defines row_xmask:8 as DPP_CTRL 0x168.
    # The CPU EXEC audit certifies full wave32 at this point for block128.
    # With masks15/15, xor8 stays in the same row and all source lanes are
    # active; old is not consumed. This does not hold for arbitrary EXEC.
    bits = c_tail.bitcast(fx.Int32)
    paired = []
    for e in range_constexpr(8):
        value = bits[e].ir_value()
        paired.append(fx.Int32(rocdl.update_dpp(
            T.i32, llvm.mlir_undef(T.i32), value, 0x168, 0xF, 0xF, False)))
    partner = _place(fx.Vector.from_elements(paired, fx.Int32).bitcast(fx.Float32), 808)
    return _place(c_tail + partner, 464)


@flyc.jit
def store_native_ps_projection(arena: fx.Tensor, c_main: fx.Vector, c_tail: fx.Vector,
                               wave: fx.Int32, lane: fx.Int32):
    """Native 32-field row stride and masked columns16..23 tail write."""
    f32 = fx.recast_iter(fx.Float32, fx.get_iter(arena))
    first_row = wave * 16 + (lane // 16) * 8
    column = lane % 16
    for e in range_constexpr(8):
        address = 0x32C00 // 4 + (first_row + e) * 32 + column
        fx.add_offset(f32, address).store(c_main[e])
        if (lane & 8) == 0:
            fx.add_offset(f32, address + 16).store(c_tail[e])


@flyc.jit
def store_native_ps_reserved(arena: fx.Tensor, square0: fx.Float32, square1: fx.Float32,
                            wave: fx.Int32, lane: fx.Int32):
    """Fields24/25 are caller-provided v509/v510 equivalents, then six zeros."""
    if lane < 16:
        f32 = fx.recast_iter(fx.Float32, fx.get_iter(arena))
        address = 0x32C60 // 4 + (wave * 16 + lane) * 32
        fx.add_offset(f32, address).store(square0)
        fx.add_offset(f32, address + 1).store(square1)
        for e in range_constexpr(6):
            fx.add_offset(f32, address + 2 + e).store(fx.Float32(0.0))


@cache
def build_projection_component():
    """Diagnostic PS geometry and persistent input staging, with no full gates."""

    @fx.struct
    class Staging:
        arena: fx.Array[fx.Uint8, PS_LDS_BYTES, 256]

    @flyc.kernel(known_block_size=(128, 1, 1))
    def mhc_ps_native_projection_component(residual: fx.Tensor, packed: fx.Tensor,
                                            partials: fx.Tensor, rows: fx.Int32):
        lane = fx.thread_idx.x % 32
        wave = fx.Int32(fx.rocdl.wave_id())
        parity = wave & 1
        source_order = [parity, parity + 2, fx.Int32(1) - parity, fx.Int32(3) - parity]
        split = fx.Int32(fx.rocdl.cluster_workgroup_id_x())
        cluster_id = fx.block_idx.x // 16
        storage = fx.SharedAllocator().allocate(Staging)
        arena = storage.arena.peek().view(fx.make_layout(PS_LDS_BYTES, 1))
        native_option2_setup()
        issue_actual_ps_fn(packed, arena, split, wave)
        for token0 in range(cluster_id * 64, rows, fx.Int32(1024), unroll=1):
            valid_rows = fx.min(rows - token0, fx.Int32(64))
            issue_actual_ps_residual(residual, arena, split, wave, token0, valid_rows)
            # All streams must finish staging before a wave reads another stream.
            tdm.tensor_wait(0)
            _memory_join()
            fx.gpu.barrier()
            c_main = _place(fx.Vector.filled(8, 0.0, fx.Float32), 456)
            c_tail = _place(fx.Vector.filled(8, 0.0, fx.Float32), 464)
            for k in range(fx.Int32(0), fx.Int32(10), fx.Int32(1), unroll=1):
                for group in range_constexpr(4):
                    a, b_hi, b_lo, b_tail = load_native_ps_ab(arena, source_order[group], wave, lane, k, group)
                    c_main, c_tail = native_ps_three_wmma(a, b_hi, b_lo, b_tail, c_main, c_tail)
                    _memory_join()
            c_tail = native_ps_tail_merge(c_tail)
            store_native_ps_projection(arena, c_main, c_tail, wave, lane)
            # Reserved zeros make the diagnostic output fully initialized. They
            # are not native R/X squares and cannot feed a complete pre call.
            store_native_ps_reserved(arena, fx.Float32(0.0), fx.Float32(0.0), wave, lane)
            _wait_lds()
            _memory_join()
            fx.gpu.barrier()
            f32 = fx.recast_iter(fx.Float32, fx.get_iter(arena))
            for segment in range_constexpr(4):
                linear = wave * 16 * 32 + lane * 4 + segment * 128
                local_row, column = linear // 32, linear % 32
                value = fx.add_offset(f32, 0x32C00 // 4 + linear).load(T.vec(4, T.f32))
                if local_row < valid_rows:
                    destination = ((split * rows + token0 + local_row) * 32 + column)
                    fx.add_offset(fx.get_iter(partials), destination).store(value)
            _wait_lds()
            _memory_join()
            fx.gpu.barrier()

    @flyc.jit
    def launch(residual: fx.Tensor, packed: fx.Tensor, partials: fx.Tensor,
               rows: fx.Int32, stream: fx.Stream):
        clusters = fx.min((rows + 63) // 64, fx.Int32(16))
        mhc_ps_native_projection_component(residual, packed, partials, rows).launch(
            grid=(clusters * 16, 1, 1), block=(128, 1, 1), cluster=(16, 1, 1), stream=stream)

    return launch
