# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Frozen helpers for the retained receive route+pack configuration.

Only the fixed public route_pack factory selects these helpers.
Function bodies retain the validated constexpr branches, memory
completion waits and publication protocol.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl._mlir import ir
from aiter.ops.flydsl.kernels.tensor_shim import buf_base_i64
from .route_pack_barriers import stage_barrier
from .route_pack_output_lds_pipeline import store_lds_pipeline
from .route_pack_output_scale_vectors import store_wave_scales


@flyc.jit
def copy_grouped_async_live(payload: fx.Pointer, scales: fx.Pointer,
                             output: fx.Pointer, output_scales: fx.Pointer,
                             staging: fx.Pointer, sources: fx.Pointer,
                             destination: fx.Int32, last_stage: fx.Int32,
                             hidden: fx.Constexpr[int], rows: fx.Constexpr[int],
                             threads: fx.Constexpr[int], pad: fx.Constexpr[int],
                             rows_per_wave: fx.Constexpr[int],
                             banks: fx.Constexpr[int], lookahead: fx.Constexpr[int],
                             input_cpol: fx.Constexpr[int], output_cpol: fx.Constexpr[int],
                             payload_layout: fx.Constexpr[int] = 0,
                             block_words: fx.Constexpr[int] = 0,
                             block_tiles: fx.Constexpr[int] = 2):
    tid = fx.Uint32(fx.thread_idx.x)
    vectors, q_words, s_words = hidden // 32, hidden // 8, hidden // 128
    q_pitch, s_pitch = q_words + pad, s_words + pad
    lanes_per_row = 32 // rows_per_wave
    columns_per_round = threads // rows
    row = tid // lanes_per_row % rows
    column = tid // (rows * lanes_per_row) * lanes_per_row + tid % lanes_per_row
    ptype = fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 16)
    gq = fx.inttoptr(ptype, buf_base_i64(payload))
    gs = fx.inttoptr(ptype, buf_base_i64(scales))
    qp, sp = staging, staging + rows * q_pitch
    # The caller proves live_rows >= rows. Every source is therefore valid;
    # no speculative/OOB input or per-vector EXEC padding mask is needed.
    source = fx.Int32(sources[row])
    global_base = fx.add_offset(gq, source * q_words + column * 4)
    for part in range_constexpr(vectors // columns_per_round):
        current_column = column + part * columns_per_round
        local_offset = row * q_pitch + current_column * 4
        gp = fx.add_offset(global_base, part * columns_per_round * 4).llvm_ptr
        lp = fx.recast_iter(fx.Int8,
                           fx.add_offset(qp, local_offset)).llvm_ptr
        fx.rocdl.global_load_async_to_lds_b128(
            gp, lp, 0, aux=ir.IntegerAttr.get(fx.Int32.ir_type, input_cpol))

    scale_vectors = s_words // 4
    active_waves = rows * scale_vectors // 32
    wave = fx.Int32(fx.rocdl.readfirstlane(fx.Int32.ir_type, tid // 32))
    if wave < active_waves:
        scale_row, scale_column = tid // scale_vectors, tid % scale_vectors * 4
        scale_source = fx.Int32(sources[scale_row])
        gp = fx.add_offset(gs, scale_source * s_words + scale_column).llvm_ptr
        lp = fx.recast_iter(fx.Int8,
                           fx.add_offset(sp, scale_row * s_pitch + scale_column)).llvm_ptr
        fx.rocdl.global_load_async_to_lds_b128(
            gp, lp, 0, aux=ir.IntegerAttr.get(fx.Int32.ir_type, 22))

    fx.rocdl.s_wait_asynccnt(0)
    stage_barrier(True)
    store_lds_pipeline(output, qp, destination, hidden, rows, threads,
                       q_pitch, banks, lookahead, output_cpol,
                       payload_layout == 1, 0, payload_layout == 2)
    store_wave_scales(output_scales, sp, destination, rows, hidden, threads,
                      pad, output_cpol, False)
    if last_stage == 0:
        stage_barrier(True)
