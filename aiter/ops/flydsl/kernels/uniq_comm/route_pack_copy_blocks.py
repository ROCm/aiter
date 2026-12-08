# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Frozen helpers for the retained receive route+pack configuration.

Only the fixed public route_pack factory selects these helpers.
Function bodies retain the validated constexpr branches, memory
completion waits and publication protocol.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl.expr import const_expr, range_constexpr

from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_base_i64,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_store as store,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    ptr_buf_tensor as view,
)

from .route_pack_barriers import stage_barrier
from .route_pack_output_banks import keep_fragments as keep_output_operands
from .route_pack_output_lds_pipeline import store_lds_pipeline
from .route_pack_output_scale_vectors import store_wave_scales


@flyc.jit
def payload_offset(
    destination: fx.Int32,
    unit: fx.Int32,
    vectors: fx.Constexpr[int],
    rows: fx.Constexpr[int],
):
    if const_expr(rows == 8):
        # Each M8 half of an APRE M16 column is an aligned 128-byte span.
        # Neighboring halves have disjoint writers and retain the M16 ABI.
        row, column = unit % 8, unit // 8
        return (
            (destination // 16 * vectors + column) * 16 + destination % 16 + row
        ) * 4
    else:
        return (destination // 16 * 16 * vectors + unit) * 4


@flyc.jit
def store_scale_vectors(
    output_scales: fx.Pointer,
    staging: fx.Pointer,
    destination: fx.Int32,
    rows: fx.Constexpr[int],
    words: fx.Constexpr[int],
    pitch: fx.Constexpr[int],
    threads: fx.Constexpr[int],
    output_cpol: fx.Constexpr[int],
    zero: fx.Constexpr[bool],
):
    """Four adjacent M128 rows form one naturally aligned global B128 store."""
    # Named subgroups own local thread ranges and disjoint M16 outputs.
    # Ordinary full-WG calls fold this modulo with known_block_size.
    tid = fx.thread_idx.x % threads
    os = view(output_scales, fx.Int32, unit_elems=4, unit_stride=1)
    for part in range_constexpr((rows * words // 4 + threads - 1) // threads):
        unit = part * threads + tid
        if unit < rows * words // 4:
            row, column = (unit % (rows // 4)) * 4, unit // (rows // 4)
            values = []
            for item in range_constexpr(4):
                value = fx.Int32(0x7F7F7F7F)
                if const_expr(not zero):
                    value = fx.Int32(staging[(row + item) * pitch + column])
                values.append(value)
            offset = (
                (destination // 128 * words + column) * 128 + destination % 128 + row
            )
            store(
                os,
                offset,
                fx.Vector.from_elements(values, fx.Int32),
                fx.Int32,
                4,
                cache_modifier=output_cpol,
            )


@flyc.jit
def copy_blocks(
    payload: fx.Pointer,
    scales: fx.Pointer,
    output: fx.Pointer,
    output_scales: fx.Pointer,
    staging: fx.Pointer,
    sources: fx.Pointer,
    destination: fx.Int32,
    live_rows: fx.Int32,
    hidden: fx.Constexpr[int],
    copy_rows: fx.Constexpr[int],
    threads: fx.Constexpr[int],
    lds_pad: fx.Constexpr[int],
    input_cpol: fx.Constexpr[int],
    output_cpol: fx.Constexpr[int],
    lds_only_barriers: fx.Constexpr[bool] = False,
    compact_scales: fx.Constexpr[bool] = False,
    unsigned_output: fx.Constexpr[bool] = False,
    last_stage: fx.Int32 = 0,
    bounded_gather_rows: fx.Constexpr[int] = 0,
    output_banks: fx.Constexpr[int] = 1,
    q_then_s_input: fx.Constexpr[bool] = False,
    output_lds_lookahead: fx.Constexpr[int] = 0,
    payload_scale_mode: fx.Constexpr[int] = 0,
):
    """Stage M16/M32/M64; store the exact M16 payload/M128 scale ABI."""
    tid = fx.Uint32(fx.thread_idx.x) if const_expr(unsigned_output) else fx.thread_idx.x
    destination = fx.Uint32(destination) if const_expr(unsigned_output) else destination
    wave, lane = tid // 32, tid % 32
    waves = threads // 32
    q_words, s_words, q_vectors = hidden // 8, hidden // 128, hidden // 32
    q_pitch = q_words + lds_pad
    s_pitch = s_words + (1 if const_expr(compact_scales) else lds_pad)
    _q_interval, _s_interval = min(128, q_words & -q_words), min(
        128, s_words & -s_words
    )
    oq = view(output, fx.Int32, unit_elems=4, unit_stride=1)
    _os = view(output_scales)
    if live_rows <= 0:
        zero = fx.Vector.filled(4, 0, fx.Int32)
        for part in range_constexpr((copy_rows * q_vectors + threads - 1) // threads):
            unit = part * threads + tid
            if unit < copy_rows * q_vectors:
                store(
                    oq,
                    payload_offset(destination, unit, q_vectors, copy_rows),
                    zero,
                    fx.Int32,
                    4,
                    cache_modifier=output_cpol,
                )
        store_wave_scales(
            output_scales,
            staging,
            fx.Int32(destination),
            copy_rows,
            hidden,
            threads,
            lds_pad,
            output_cpol,
            True,
        )
    else:
        ptype = fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 16)
        gq = fx.inttoptr(ptype, buf_base_i64(payload))
        gs = fx.inttoptr(ptype, buf_base_i64(scales))
        qp, sp = staging, staging + copy_rows * q_pitch
        q_units = fx.make_view(qp, fx.make_layout((copy_rows * q_pitch, 4), (1, 1)))
        copy128 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
        for part in range_constexpr(
            0 if bounded_gather_rows > 0 or q_then_s_input else copy_rows // waves
        ):
            row = part * waves + wave
            row_source = fx.Int32(sources[row])
            # FlyDSL has no typed readfirstlane. This metadata address is
            # uniform inside a wave; its SGPR result controls whole-row loads.
            row_source = fx.Int32(fx.rocdl.readfirstlane(fx.Int32.ir_type, row_source))
            if row_source >= 0:
                for batch in range_constexpr((q_vectors + 31) // 32):
                    unit = batch * 32 + lane
                    if unit < q_vectors:
                        gp = fx.add_offset(gq, row_source * q_words + unit * 4).llvm_ptr
                        lp = fx.recast_iter(
                            fx.Int8, fx.add_offset(qp, row * q_pitch + unit * 4)
                        ).llvm_ptr
                        fx.rocdl.global_load_async_to_lds_b128(
                            gp,
                            lp,
                            0,
                            aux=ir.IntegerAttr.get(fx.Int32.ir_type, input_cpol),
                        )
                if const_expr(s_words % 4 == 0):
                    for batch in range_constexpr((s_words // 4 + 31) // 32):
                        unit = batch * 32 + lane
                        if unit < s_words // 4:
                            gp = fx.add_offset(
                                gs, row_source * s_words + unit * 4
                            ).llvm_ptr
                            lp = fx.recast_iter(
                                fx.Int8, fx.add_offset(sp, row * s_pitch + unit * 4)
                            ).llvm_ptr
                            fx.rocdl.global_load_async_to_lds_b128(
                                gp, lp, 0, aux=ir.IntegerAttr.get(fx.Int32.ir_type, 22)
                            )
                else:
                    for batch in range_constexpr((s_words // 2 + 31) // 32):
                        unit = batch * 32 + lane
                        if unit < s_words // 2:
                            gp = fx.add_offset(
                                gs, row_source * s_words + unit * 2
                            ).llvm_ptr
                            lp = fx.recast_iter(
                                fx.Int8, fx.add_offset(sp, row * s_pitch + unit * 2)
                            ).llvm_ptr
                            fx.rocdl.global_load_async_to_lds_b64(
                                gp, lp, 0, aux=ir.IntegerAttr.get(fx.Int32.ir_type, 22)
                            )
            else:
                for batch in range_constexpr((q_vectors + 31) // 32):
                    unit = batch * 32 + lane
                    if unit < q_vectors:
                        fragment = fx.make_rmem_tensor(4, fx.Int32)
                        fragment.store(fx.Vector.filled(4, 0, fx.Int32))
                        fx.copy(
                            copy128,
                            fragment,
                            fx.slice(q_units, (row * q_pitch + unit * 4, None)),
                        )
                for batch in range_constexpr((s_words + 31) // 32):
                    column = batch * 32 + lane
                    if column < s_words:
                        fx.ptr_store(fx.Int32(0x7F7F7F7F), sp + row * s_pitch + column)
        fx.rocdl.s_wait_asynccnt(0)
        stage_barrier(lds_only_barriers)
        _retained_payload = fx.Vector.filled(
            (copy_rows * q_vectors + threads - 1) // threads * 4, 0, fx.Int32
        )
        hold = (
            4
            if const_expr(payload_scale_mode == 2)
            else 16 if const_expr(payload_scale_mode in (3, 6)) else 0
        )
        retained_output = store_lds_pipeline(
            output,
            qp,
            fx.Int32(destination),
            hidden,
            copy_rows,
            threads,
            q_pitch,
            output_banks,
            output_lds_lookahead,
            output_cpol,
            False,
            hold,
        )
        store_wave_scales(
            output_scales,
            sp,
            fx.Int32(destination),
            copy_rows,
            hidden,
            threads,
            lds_pad,
            output_cpol,
            False,
        )
        if const_expr(hold > 0):
            keep_output_operands(
                retained_output, hold * 5, fx.Vector.filled(1, 0, fx.Int32), 0
            )
        if last_stage == 0:
            stage_barrier(lds_only_barriers)
