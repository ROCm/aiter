# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Routing-aware final combine with the accepted full-H rank-batch schedule."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr

from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_base_i64, buf_copy_load as load, buf_copy_store as store, ptr_buf_tensor as view,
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


def _build_routed_combine_full(*, world, tokens, hidden, experts, route_k, rows, chunk_h,
                         skip_empty=True, advance_epoch=True, tdm_output=True):
    """One wave owns a token; missing rank contributions are exactly zero."""
    if world != 4 or rows not in (4, 8) or tokens % rows or hidden % chunk_h or chunk_h % 256:
        raise ValueError("Routed combine requires aligned EP4 token stripes")
    threads = rows * 32
    total = tokens * hidden
    fragments = chunk_h // 256
    h_chunks = hidden // chunk_h

    @flyc.kernel(name=f"uniq_combine_routed_m{rows}h{chunk_h}_skip{int(skip_empty)}_tdmout{int(tdm_output)}",
                 known_block_size=(threads, 1, 1))
    def kernel(partials: fx.Pointer, shared: fx.Pointer, out: fx.Pointer,
               counters: fx.Pointer, ids: fx.Pointer):
        wave, lane = fx.thread_idx.x // 32, fx.thread_idx.x % 32
        if const_expr(tdm_output):
            data_storage = fx.SharedAllocator().allocate(fx.Array[fx.BFloat16, rows * chunk_h]).peek()
            data = data_storage.view(fx.make_layout((rows * chunk_h, 8), (1, 1)))
            lds_copy = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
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
            if const_expr(tdm_output):
                fragment_out = fx.make_rmem_tensor(8, fx.BFloat16)
                fragment_out.store(acc.to(fx.BFloat16))
                offset = wave * chunk_h + fragment * 256 + lane * 8
                fx.copy(lds_copy, fragment_out, fx.slice(data, (offset, None)))
            else:
                store(view(out, fx.BFloat16, unit_elems=8, unit_stride=1), col,
                      acc.to(fx.BFloat16), fx.BFloat16, 8, cache_modifier=23)
        if const_expr(tdm_output):
            # Shader Programming Guide 4.2.1 and ISA 10.11.1: retire all LDS
            # writes before TensorStore, then retire its DEV-scope completion
            # before a later kernel consumes the output. Input loading stays
            # in registers; no five-plane TDM input staging is introduced.
            fx.rocdl.s_wait_dscnt(0)
            fx.gpu.barrier()
            tile = (rows, chunk_h)
            first = fx.block_idx.x // h_chunks * rows
            address = buf_base_i64(out) + fx.Int64(first) * hidden * 2
            ptype = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Global, 16)
            global_rows = fx.make_view(fx.inttoptr(ptype, address),
                                      fx.make_layout((rows, hidden), (hidden, 1)))
            atom, coordinates = fx.rocdl.cdna5.make_tiled_tdm_atom(
                fx.rocdl.TensorStore(cache_modifier=23), global_rows,
                fx.make_layout(tile, (chunk_h, 1)), tile, num_warps=rows)
            box = data_storage.view(fx.make_layout((tile, 1), ((chunk_h, 1), rows * chunk_h)))
            shared_part, global_part = fx.rocdl.cdna5.tdm_partition(
                atom, wave, fx.make_layout(rows, 1), box,
                fx.zipped_divide(coordinates, tile)[None, (0, None)])
            fx.copy(atom, shared_part[None, 0], global_part[None, fx.block_idx.x % h_chunks])
            fx.rocdl.s_wait_tensorcnt(0)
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


def _build_routed_combine_rankbatch(*, world, tokens, hidden, experts, route_k, rows, chunk_h,
                         skip_empty=True, advance_epoch=True, tdm_output=True, rank_batch=2, load_cpol=17, shared_cpol=18):
    """One wave owns a token; missing rank contributions are exactly zero."""
    if world != 4 or rows not in (4, 8) or tokens % rows or hidden % chunk_h or chunk_h % 256:
        raise ValueError("Routed combine requires aligned EP4 token stripes")
    if rank_batch not in (2, 3, 4):
        raise ValueError('Rank batches preserve at least the first two rank planes')
    if load_cpol not in (17,21,22) or shared_cpol not in (18,22):
        raise ValueError('Unknown DEV load-retention hint')
    threads = rows * 32
    total = tokens * hidden
    fragments = chunk_h // 256
    h_chunks = hidden // chunk_h

    @flyc.kernel(name=f"uniq_combine_routed_m{rows}h{chunk_h}_skip{int(skip_empty)}_tdmout{int(tdm_output)}_rankbatch{rank_batch}_lcp{load_cpol}_scp{shared_cpol}",
                 known_block_size=(threads, 1, 1))
    def kernel(partials: fx.Pointer, shared: fx.Pointer, out: fx.Pointer,
               counters: fx.Pointer, ids: fx.Pointer):
        wave, lane = fx.thread_idx.x // 32, fx.thread_idx.x % 32
        if const_expr(tdm_output):
            data_storage = fx.SharedAllocator().allocate(fx.Array[fx.BFloat16, rows * chunk_h]).peek()
            data = data_storage.view(fx.make_layout((rows * chunk_h, 8), (1, 1)))
            lds_copy = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
        token = fx.block_idx.x // h_chunks * rows + wave
        h = fx.block_idx.x % h_chunks * chunk_h
        gid = fx.Int32(-1)
        if const_expr(skip_empty):
            if lane < route_k:
                gid = fx.Int32(load(view(ids), token * (route_k + 1) + lane))
        # Shader Programming Guide 4.2.1, Table 19: NT or RT_NT
        # lowers far-cache priority for the large partial planes, while
        # shared data keeps HT/NT_HT. Scope and completion stay DEV.
        source = view(partials, fx.Int32, unit_elems=4, unit_stride=1)
        shared_source = view(shared, fx.Int32, unit_elems=4, unit_stride=1)
        packed = [[None for _ in range(fragments)] for _ in range(5)]
        totals = [None for _ in range(fragments)]
        # Keep the full H fragment group in flight while shortening the live
        # rank-plane set. Original rank order and BF16 rounding are unchanged.
        for peer in range_constexpr(rank_batch):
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
                                 fx.Int32, 4, cache_modifier=load_cpol)
                packed[peer][fragment] = value
        fx.rocdl.sched_barrier(0)
        for fragment in range_constexpr(fragments):
            totals[fragment] = _mix_first_bf16(packed[0][fragment], packed[1][fragment])
            for peer in range_constexpr(2, rank_batch):
                totals[fragment] = _mix_add_bf16(totals[fragment], packed[peer][fragment], 8)
        for peer in range_constexpr(rank_batch, 5):
            present = fx.Int32(1)
            if const_expr(skip_empty and peer < 4):
                present = fx.Int32(fx.rocdl.ballot(fx.Int32.ir_type,
                    (gid >= peer * (experts + 1)) &
                    (gid < peer * (experts + 1) + experts)))
            for fragment in range_constexpr(fragments):
                col = token * hidden + h + fragment * 256 + lane * 8
                value = fx.Vector.filled(4, 0, fx.Int32)
                if const_expr(peer == 4):
                    value = load(shared_source, col // 2,
                                 fx.Int32, 4, cache_modifier=shared_cpol)
                else:
                    if present != 0:
                        value = load(source, (peer * total + col) // 2,
                                     fx.Int32, 4, cache_modifier=load_cpol)
                packed[peer][fragment] = value
            fx.rocdl.sched_barrier(0)
            for fragment in range_constexpr(fragments):
                totals[fragment] = _mix_add_bf16(totals[fragment], packed[peer][fragment], 8)
        for fragment in range_constexpr(fragments):
            acc = totals[fragment]
            col = token * hidden + h + fragment * 256 + lane * 8
            if const_expr(tdm_output):
                fragment_out = fx.make_rmem_tensor(8, fx.BFloat16)
                fragment_out.store(acc.to(fx.BFloat16))
                offset = wave * chunk_h + fragment * 256 + lane * 8
                fx.copy(lds_copy, fragment_out, fx.slice(data, (offset, None)))
            else:
                store(view(out, fx.BFloat16, unit_elems=8, unit_stride=1), col,
                      acc.to(fx.BFloat16), fx.BFloat16, 8, cache_modifier=23)
        if const_expr(tdm_output):
            # Shader Programming Guide 4.2.1 and ISA 10.11.1: retire all LDS
            # writes before TensorStore, then retire its DEV-scope completion
            # before a later kernel consumes the output. Input loading stays
            # in registers; no five-plane TDM input staging is introduced.
            fx.rocdl.s_wait_dscnt(0)
            fx.gpu.barrier()
            tile = (rows, chunk_h)
            first = fx.block_idx.x // h_chunks * rows
            address = buf_base_i64(out) + fx.Int64(first) * hidden * 2
            ptype = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Global, 16)
            global_rows = fx.make_view(fx.inttoptr(ptype, address),
                                      fx.make_layout((rows, hidden), (hidden, 1)))
            atom, coordinates = fx.rocdl.cdna5.make_tiled_tdm_atom(
                fx.rocdl.TensorStore(cache_modifier=23), global_rows,
                fx.make_layout(tile, (chunk_h, 1)), tile, num_warps=rows)
            box = data_storage.view(fx.make_layout((tile, 1), ((chunk_h, 1), rows * chunk_h)))
            shared_part, global_part = fx.rocdl.cdna5.tdm_partition(
                atom, wave, fx.make_layout(rows, 1), box,
                fx.zipped_divide(coordinates, tile)[None, (0, None)])
            fx.copy(atom, shared_part[None, 0], global_part[None, fx.block_idx.x % h_chunks])
            fx.rocdl.s_wait_tensorcnt(0)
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


def build_routed_combine(*, world, tokens, hidden, experts, route_k, rows, chunk_h,
                         skip_empty=True, advance_epoch=True, tdm_output=True, rank_batch=None, load_cpol=17, shared_cpol=18):
    """Use the measured four-rank batch on the accepted EP4 prefill shape."""
    options = dict(world=world, tokens=tokens, hidden=hidden, experts=experts,
                   route_k=route_k, rows=rows, chunk_h=chunk_h,
                   skip_empty=skip_empty, advance_epoch=advance_epoch, tdm_output=tdm_output)
    if rank_batch is None:
        if (world == 4 and tokens == 8192 and hidden == 7168 and experts == 64
                and route_k == 8 and rows == 4 and chunk_h == 1792
                and skip_empty and not advance_epoch and tdm_output):
            rank_batch = 4
        else:
            return _build_routed_combine_full(**options)
    return _build_routed_combine_rankbatch(**options, rank_batch=rank_batch,load_cpol=load_cpol,shared_cpol=shared_cpol)
