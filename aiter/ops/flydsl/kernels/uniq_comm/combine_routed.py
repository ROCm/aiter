# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Routing-aware final combine with the accepted full-H rank-batch schedule."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr

from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_base_i64,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_load as load,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    ptr_buf_tensor as view,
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
            "=v,v,v",
            has_side_effects=False,
        )
        values.append(fx.Float32(value))
    return fx.Vector.from_elements(values, fx.Float32)


def _mix_first_bf16(first, second):
    # FlyDSL 0.5 has no typed BF16/F32 mixed add atom. CDNA5 ISA
    # 15.10 pp.442-443 permits BF16 selection for both addends. Multiplication
    # by exactly 1.0 keeps the ordered FP32 sum of the first two rank planes.
    values = []
    for index in range(8):
        value = llvm.inline_asm(
            fx.Float32.ir_type,
            [first[index // 2].ir_value(), second[index // 2].ir_value()],
            "v_fma_mix_f32_bf16 $0, 1.0, $1, $2 "
            + f"op_sel:[0,{index % 2},{index % 2}] op_sel_hi:[0,1,1]",
            "=v,v,v",
            has_side_effects=False,
        )
        values.append(fx.Float32(value))
    return fx.Vector.from_elements(values, fx.Float32)


def build_routed_combine(*, world, tokens, hidden, experts, route_k, token_capacity=None, runtime_extent=False):
    """One wave owns a token; missing rank contributions are exactly zero."""
    if (world, hidden, experts, route_k) not in (
        (4, 7168, 64, 8), (4, 5120, 96, 6)
    ) or tokens < 0:
        raise ValueError("Unsupported EP4 unique-communication combine profile")
    physical_tokens = tokens if token_capacity is None else token_capacity
    if not 0 <= tokens <= physical_tokens:
        raise ValueError("Combine exceeds the fixed peer-plane capacity")
    rows = 4
    chunk_h = hidden // 4
    skip_empty = True
    tdm_output = True
    rank_batch = 4
    load_cpol = 17
    shared_cpol = 18
    threads = rows * 32
    total = physical_tokens * hidden
    wide_planes = world * total * 2 > 0xFFFFFFFF
    fragments = chunk_h // 256
    h_chunks = hidden // chunk_h

    @flyc.kernel(
        name=f"uniq_combine_routed_m{rows}h{chunk_h}_skip{int(skip_empty)}_tdmout{int(tdm_output)}_rankbatch{rank_batch}_lcp{load_cpol}_scp{shared_cpol}",
        known_block_size=(threads, 1, 1),
    )
    def kernel(
        partials: fx.Pointer,
        shared: fx.Pointer,
        out: fx.Pointer,
        counters: fx.Pointer,
        ids: fx.Pointer,
        execution_tokens: fx.Int32,
    ):
        wave, lane = fx.thread_idx.x // 32, fx.thread_idx.x % 32
        data_storage = (
            fx.SharedAllocator().allocate(fx.Array[fx.BFloat16, rows * chunk_h]).peek()
        )
        data = data_storage.view(fx.make_layout((rows * chunk_h, 8), (1, 1)))
        lds_copy = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
        token = fx.block_idx.x // h_chunks * rows + wave
        h = fx.block_idx.x % h_chunks * chunk_h
        gid = fx.Int32(-1)
        if (lane < route_k) & (token < (execution_tokens if const_expr(runtime_extent) else fx.Int32(tokens))):
            gid = fx.Int32(load(view(ids), token * (route_k + 1) + lane))
        # Shader Programming Guide 4.2.1, Table 19: NT or RT_NT
        # lowers far-cache priority for the large partial planes, while
        # shared data keeps HT/NT_HT. Scope and completion stay DEV.
        source = view(partials, fx.Int32, unit_elems=4, unit_stride=1)
        shared_source = view(shared, fx.Int32, unit_elems=4, unit_stride=1)
        if const_expr(wide_planes):
            # A row-relative buffer keeps VADDR below 4 GiB. Rank/row bases
            # are formed in 64 bits before multiplying by the byte stride.
            token64 = fx.Int64(fx.rocdl.readfirstlane(fx.Int32.ir_type, token))
            shared_source = view(
                buf_base_i64(shared) + token64 * hidden * 2,
                fx.Int32,
                unit_elems=4,
                unit_stride=1,
            )
        packed = [[None for _ in range(fragments)] for _ in range(5)]
        totals = [None for _ in range(fragments)]
        # Keep the full H fragment group in flight while shortening the live
        # rank-plane set. Original rank order and BF16 rounding are unchanged.
        for peer in range_constexpr(rank_batch):
            plane_source = source
            if const_expr(wide_planes):
                plane_source = view(
                    buf_base_i64(partials)
                    + (fx.Int64(peer) * physical_tokens + token64) * hidden * 2,
                    fx.Int32,
                    unit_elems=4,
                    unit_stride=1,
                )
            present = fx.Int32(1)
            present = fx.Int32(
                fx.rocdl.ballot(
                    fx.Int32.ir_type,
                    (gid >= peer * (experts + 1))
                    & (gid < peer * (experts + 1) + experts),
                )
            )
            for fragment in range_constexpr(fragments):
                col = token * hidden + h + fragment * 256 + lane * 8
                index = (
                    (h + fragment * 256 + lane * 8) // 2
                    if const_expr(wide_planes)
                    else (peer * total + col) // 2
                )
                value = fx.Vector.filled(4, 0, fx.Int32)
                if present != 0:
                    value = load(
                        plane_source,
                        index,
                        fx.Int32,
                        4,
                        cache_modifier=load_cpol,
                    )
                packed[peer][fragment] = value
        fx.rocdl.sched_barrier(0)
        for fragment in range_constexpr(fragments):
            totals[fragment] = _mix_first_bf16(packed[0][fragment], packed[1][fragment])
            for peer in range_constexpr(2, rank_batch):
                totals[fragment] = _mix_add_bf16(
                    totals[fragment], packed[peer][fragment], 8
                )
        for peer in range_constexpr(rank_batch, 5):
            present = fx.Int32(1)
            if const_expr(skip_empty and peer < 4):
                present = fx.Int32(
                    fx.rocdl.ballot(
                        fx.Int32.ir_type,
                        (gid >= peer * (experts + 1))
                        & (gid < peer * (experts + 1) + experts),
                    )
                )
            for fragment in range_constexpr(fragments):
                col = token * hidden + h + fragment * 256 + lane * 8
                value = fx.Vector.filled(4, 0, fx.Int32)
                if const_expr(peer == 4):
                    if const_expr(not runtime_extent and tokens % rows == 0) or token < (execution_tokens if const_expr(runtime_extent) else fx.Int32(tokens)):
                        index = (
                            (h + fragment * 256 + lane * 8) // 2
                            if const_expr(wide_planes)
                            else col // 2
                        )
                        value = load(
                            shared_source,
                            index,
                            fx.Int32,
                            4,
                            cache_modifier=shared_cpol,
                        )
                else:
                    if present != 0:
                        value = load(
                            source,
                            (peer * total + col) // 2,
                            fx.Int32,
                            4,
                            cache_modifier=load_cpol,
                        )
                packed[peer][fragment] = value
            fx.rocdl.sched_barrier(0)
            for fragment in range_constexpr(fragments):
                totals[fragment] = _mix_add_bf16(
                    totals[fragment], packed[peer][fragment], 8
                )
        for fragment in range_constexpr(fragments):
            acc = totals[fragment]
            col = token * hidden + h + fragment * 256 + lane * 8
            fragment_out = fx.make_rmem_tensor(8, fx.BFloat16)
            fragment_out.store(acc.to(fx.BFloat16))
            offset = wave * chunk_h + fragment * 256 + lane * 8
            fx.copy(lds_copy, fragment_out, fx.slice(data, (offset, None)))
        fx.rocdl.s_wait_dscnt(0)
        fx.gpu.barrier()
        tile = (rows, chunk_h)
        first = fx.block_idx.x // h_chunks * rows
        address = buf_base_i64(out) + fx.Int64(first) * hidden * 2
        ptype = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Global, 16)
        # CDNA5 ISA 10.11.2/10.11.6 drops stores beyond tensor_dim. Limit the
        # final descriptor to the live rows, while all waves still join LDS.
        live_rows = (
            rows
            if const_expr(not runtime_extent and tokens % rows == 0)
            else fx.min(fx.Int32(rows), (execution_tokens if const_expr(runtime_extent) else fx.Int32(tokens)) - first)
        )
        global_rows = fx.make_view(
            fx.inttoptr(ptype, address),
            fx.make_layout((live_rows, hidden), (hidden, 1)),
        )
        atom, coordinates = fx.rocdl.cdna5.make_tiled_tdm_atom(
            fx.rocdl.TensorStore(cache_modifier=23),
            global_rows,
            fx.make_layout(tile, (chunk_h, 1)),
            tile,
            num_warps=rows,
        )
        box = data_storage.view(
            fx.make_layout((tile, 1), ((chunk_h, 1), rows * chunk_h))
        )
        shared_part, global_part = fx.rocdl.cdna5.tdm_partition(
            atom,
            wave,
            fx.make_layout(rows, 1),
            box,
            fx.zipped_divide(coordinates, tile)[None, (0, None)],
        )
        fx.copy(
            atom, shared_part[None, 0], global_part[None, fx.block_idx.x % h_chunks]
        )
        fx.rocdl.s_wait_tensorcnt(0)
        # A separate scatter-ready rendezvous already advances counters[1].
        # Its consumer must not increment that epoch for a second time.

    @flyc.jit
    def run(
        partials: fx.Pointer,
        shared: fx.Pointer,
        out: fx.Pointer,
        counters: fx.Pointer,
        ids: fx.Pointer,
        stream: fx.Stream,
    ):
        if const_expr(tokens > 0):
            kernel(partials, shared, out, counters, ids, fx.Int32(tokens)).launch(
                grid=((tokens + rows - 1) // rows * h_chunks,),
                block=(threads,),
                stream=stream,
            )


    @flyc.jit
    def run_runtime(
        partials: fx.Pointer,
        shared: fx.Pointer,
        out: fx.Pointer,
        counters: fx.Pointer,
        ids: fx.Pointer,
        execution_tokens: fx.Int32, stream: fx.Stream,
    ):
        if execution_tokens > 0:
            kernel(partials, shared, out, counters, ids, execution_tokens).launch(
                grid=((execution_tokens + rows - 1) // rows * h_chunks,),
                block=(threads,),
                stream=stream,
            )

    run = run_runtime if runtime_extent else run


    return run
