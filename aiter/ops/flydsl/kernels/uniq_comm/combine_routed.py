# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Routing-aware final combine copied from the task6_cycle28 best candidate."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr

from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_load as load, buf_copy_store as store, ptr_buf_tensor as view,
)

def _mix_add_bf16(acc, packed, count=8):
    # FlyDSL 0.5 has no typed mixed BF16/F32 FMA. CDNA5 ISA section
    # 15.10, pp. 442-443 defines BF16 low/high selection independently of
    # the F32 accumulator. Multiplication by 1.0 retains ordered F32 sums.
    # These experimental kernels must still pass exact rounding tests.
    values = []
    for index in range(count):
        value = llvm.inline_asm(
            fx.Float32.ir_type,
            [packed[index // 2].ir_value(), acc[index].ir_value()],
            "v_fma_mix_f32_bf16 $0, 1.0, $1, $2 "
            + f"op_sel:[0,{index % 2},0] op_sel_hi:[0,1,0]",
            "=v,v,v", has_side_effects=False)
        values.append(fx.Float32(value))
    return fx.Vector.from_elements(values, fx.Float32)


def _mix_first_bf16(first, second):
    # FlyDSL 0.5 has no typed BF16/F32 mixed add atom. CDNA5 ISA
    # 15.10 pp.442-443 permits BF16 selection for both addends. Multiplication
    # by exactly 1.0 keeps the ordered FP32 sum of the first two rank planes.
    values = []
    for index in range(8):
        value = llvm.inline_asm(fx.Float32.ir_type,
            [first[index // 2].ir_value(), second[index // 2].ir_value()],
            "v_fma_mix_f32_bf16 $0, 1.0, $1, $2 "
            + f"op_sel:[0,{index % 2},{index % 2}] op_sel_hi:[0,1,1]",
            "=v,v,v", has_side_effects=False)
        values.append(fx.Float32(value))
    return fx.Vector.from_elements(values, fx.Float32)


def build_routed_combine(*, world, tokens, hidden, experts, route_k, rows, chunk_h,
                         skip_empty=True, advance_epoch=True):
    """One wave owns a token; missing rank contributions are exactly zero."""
    if world != 4 or rows not in (4, 8) or tokens % rows or hidden % chunk_h or chunk_h % 256:
        raise ValueError("Routed combine requires aligned EP4 token stripes")
    threads = rows * 32
    total = tokens * hidden
    fragments = chunk_h // 256
    h_chunks = hidden // chunk_h

    @flyc.kernel(name=f"uniq_combine_routed_m{rows}h{chunk_h}_skip{int(skip_empty)}",
                 known_block_size=(threads, 1, 1))
    def kernel(partials: fx.Pointer, shared: fx.Pointer, out: fx.Pointer,
               counters: fx.Pointer, ids: fx.Pointer):
        wave, lane = fx.thread_idx.x // 32, fx.thread_idx.x % 32
        token = fx.block_idx.x // h_chunks * rows + wave
        h = fx.block_idx.x % h_chunks * chunk_h
        gid = fx.Int32(-1)
        if const_expr(skip_empty):
            if lane < route_k:
                gid = fx.Int32(load(view(ids), token * (route_k + 1) + lane))
        source = view(partials, fx.Int32, unit_elems=4, unit_stride=1)
        shared_source = view(shared, fx.Int32, unit_elems=4, unit_stride=1)
        packed = [[None for _ in range(fragments)] for _ in range(5)]
        for peer in range_constexpr(4):
            present = fx.Int32(1)
            if const_expr(skip_empty):
                present = fx.Int32(fx.rocdl.ballot(fx.Int32.ir_type,
                    (gid >= peer * (experts + 1)) &
                    (gid < peer * (experts + 1) + experts)))
            for fragment in range_constexpr(fragments):
                col = token * hidden + h + fragment * 256 + lane * 8
                value = fx.Vector.filled(4, 0, fx.Int32)
                if present != 0:
                    value = load(source, (peer * total + col) // 2,
                                 fx.Int32, 4, cache_modifier=22)
                packed[peer][fragment] = value
        for fragment in range_constexpr(fragments):
            col = token * hidden + h + fragment * 256 + lane * 8
            packed[4][fragment] = load(shared_source, col // 2,
                                       fx.Int32, 4, cache_modifier=22)
        fx.rocdl.sched_barrier(0)
        for fragment in range_constexpr(fragments):
            acc = _mix_first_bf16(packed[0][fragment], packed[1][fragment])
            for peer in range_constexpr(2, 5):
                acc = _mix_add_bf16(acc, packed[peer][fragment], 8)
            col = token * hidden + h + fragment * 256 + lane * 8
            store(view(out, fx.BFloat16, unit_elems=8, unit_stride=1), col,
                  acc.to(fx.BFloat16), fx.BFloat16, 8, cache_modifier=23)
        # A separate scatter-ready rendezvous already advances counters[1].
        # Its consumer must not increment that epoch for a second time.
        if const_expr(advance_epoch):
            if (fx.block_idx.x == 0) & (fx.thread_idx.x == 0):
                epochs = view(counters, fx.Int64)
                store(epochs, 1, load(epochs, 1, fx.Int64) + fx.Int64(1), fx.Int64)

    @flyc.jit
    def run(partials: fx.Pointer, shared: fx.Pointer, out: fx.Pointer,
            counters: fx.Pointer, ids: fx.Pointer, stream: fx.Stream):
        kernel(partials, shared, out, counters, ids).launch(
            grid=(tokens // rows * h_chunks,), block=(threads,), stream=stream)

    return run
