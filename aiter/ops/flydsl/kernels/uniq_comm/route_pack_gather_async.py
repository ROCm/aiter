# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Gather full-live FP4 rows into APRE layout with two named-barrier cohorts."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm, rocdl
from flydsl.expr import const_expr, range_constexpr

from aiter.ops.flydsl.kernels.tensor_shim import buf_base_i64

from .route_pack_barriers import (
    BARRIER_POINTER_TYPE,
    allocate_named_barrier,
    compiler_barrier,
    named_lds_barrier,
    stage_barrier,
)
from .route_pack_output_lds_pipeline import store_lds_pipeline
from .route_pack_output_scale_vectors import store_wave_scales


@flyc.jit
def gather_async(
    payload: fx.Pointer,
    scales: fx.Pointer,
    output: fx.Pointer,
    output_scales: fx.Pointer,
    staging: fx.Pointer,
    sources: fx.Pointer,
    destination: fx.Int32,
    actual_rows: fx.Int32,
    hidden: fx.Constexpr[int],
    pad: fx.Constexpr[int],
    banks: fx.Constexpr[int],
    lookahead: fx.Constexpr[int],
    input_cpol: fx.Constexpr[int],
    output_cpol: fx.Constexpr[int],
    wide_addresses: fx.Constexpr[bool] = False,
):
    first = allocate_named_barrier(8)
    second = allocate_named_barrier(8)
    stage_barrier(True)
    tid = fx.Uint32(fx.thread_idx.x % 256)
    # FlyDSL0.5 lacks a typed readfirstlane wrapper. Cohort index, block loop
    # and barrier selection are uniform within every wave of the cohort.
    group = fx.Int32(fx.rocdl.readfirstlane(fx.Int32.ir_type, fx.thread_idx.x // 256))
    barrier = (group == 0).select(first, second)
    pointer = llvm.IntToPtrOp(
        ir.Type.parse(BARRIER_POINTER_TYPE), barrier.ir_value()
    ).result
    rocdl.s_barrier_join(pointer)
    compiler_barrier()
    qw, sw, vectors = hidden // 8, hidden // 128, hidden // 32
    qpitch, spitch = qw + pad, sw + pad
    qp = staging + group * 16 * (qpitch + spitch)
    sp = qp + 16 * qpitch
    ptype = fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 16)
    gq = fx.inttoptr(ptype, buf_base_i64(payload))
    gs = fx.inttoptr(ptype, buf_base_i64(scales))
    row, column = tid // 16, tid % 16
    wave = fx.Int32(fx.rocdl.readfirstlane(fx.Int32.ir_type, tid // 32))
    scale_vectors, scale_waves = sw // 4, 16 * (sw // 4) // 32
    for block in range(group, actual_rows // 16, 2):
        source = fx.Int32(sources[block * 16 + row])
        source_index = fx.Int64(source) if const_expr(wide_addresses) else source
        base = fx.add_offset(gq, source_index * qw + column * 4)
        for part in range_constexpr(vectors // 16):
            gp = fx.add_offset(base, part * 16 * 4).llvm_ptr
            lp = fx.recast_iter(
                fx.Int8, fx.add_offset(qp, row * qpitch + (column + part * 16) * 4)
            ).llvm_ptr
            # The pinned typed-copy API has no async-to-LDS B128 atom.
            # ISA10.8 supplies the same aligned full-live transfer as the
            # retained grouped-r2 copier; no input addresses are speculative.
            fx.rocdl.global_load_async_to_lds_b128(
                gp, lp, 0, aux=ir.IntegerAttr.get(fx.Int32.ir_type, input_cpol)
            )
        if wave < scale_waves:
            scale_row, scale_column = tid // scale_vectors, tid % scale_vectors * 4
            scale_source = fx.Int32(sources[block * 16 + scale_row])
            scale_index = (
                fx.Int64(scale_source) if const_expr(wide_addresses) else scale_source
            )
            gp = fx.add_offset(gs, scale_index * sw + scale_column).llvm_ptr
            lp = fx.recast_iter(
                fx.Int8, fx.add_offset(sp, scale_row * spitch + scale_column)
            ).llvm_ptr
            fx.rocdl.global_load_async_to_lds_b128(
                gp, lp, 0, aux=ir.IntegerAttr.get(fx.Int32.ir_type, 22)
            )
        fx.rocdl.s_wait_asynccnt(0)
        named_lds_barrier(barrier)
        store_lds_pipeline(
            output,
            qp,
            destination + block * 16,
            hidden,
            16,
            256,
            qpitch,
            banks,
            lookahead,
            output_cpol,
            False,
            0,
            False,
            group * 256,
        )
        store_wave_scales(
            output_scales,
            sp,
            destination + block * 16,
            16,
            hidden,
            256,
            pad,
            output_cpol,
            False,
            group * 256,
        )
        named_lds_barrier(barrier)
    stage_barrier(True)
