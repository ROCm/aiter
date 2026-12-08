# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Ordered sparse reduction with disjoint H-wave producers and SYS TDM output."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
from flydsl.expr import const_expr, range_constexpr
from aiter.ops.flydsl.kernels import communication_ops_utils as comm
from aiter.ops.flydsl.kernels.tensor_shim import buf_base_i64, buf_copy_load as load, ptr_buf_tensor as view
from aiter.ops.flydsl.kernels.uniq_comm.reduce_scatter_direct_tdm import _ordered_add
from aiter.ops.flydsl.kernels.uniq_comm.combine_routed import _mix_first_bf16
from aiter.ops.flydsl.kernels.uniq_comm.rank_rendezvous import (
    completion_state_size, retire_scatter_grid,
)


@flyc.jit
def _load_gvs_source(grouped: fx.Pointer, mapped: fx.Int32, column: fx.Int32,
                       hidden: fx.Constexpr[int]):
    # Typed generic loads let LLVM model LOADcnt retirement. Force only the
    # source row uniform; columns retain their exact per-lane eight-BF16 ABI.
    # CDNA5 ISA 10.5 permits SGPR base plus u32 VADDR byte offset (GVS).
    base=fx.Int64(buf_base_i64(grouped))+fx.Int64(comm.wave_uniform_i32(mapped))*(hidden*2)
    ptype=fx.PointerType.get(fx.BFloat16.ir_type,fx.AddressSpace.Global,16)
    pointer=fx.inttoptr(ptype,base)+column
    return fx.generic_load(pointer,count=8,nontemporal=True)


def build_direct_tdm_reduce_scatter(*, rank, world, tokens, hidden, route_k,
        partial_offset, staging_offset, ready_offset, queues=4, chunk_rows=2048,
        workers=16384, tile_m=2, chunk_h=7168, interleave_origins=True,
        source_rows=0, alias_epoch_storage=True, input_cpol=22, fast_index=True,
        direct_tdm=True, skip_empty_output=True, group_parts=7, ring_stages=1,
        h_waves=4, task_buffers=1, row_only=True, fused_rendezvous=False,
        flag_offset=0, completion_group=64, arrival_bits=64, release_only=False,
        padded_arrivals=False):
    if (world != 4 or not 0 <= rank < world or tokens != 8192 or hidden != 7168
            or route_k != 8 or tile_m != 2 or workers * task_buffers != world * tokens // tile_m or task_buffers not in (1,2,4)
            or (chunk_h,ring_stages,h_waves) != (7168,1,4)
            or not interleave_origins or not fast_index or not direct_tdm or not skip_empty_output
            or source_rows <= 0 or source_rows * hidden * 2 > 0xffffffff
            or group_parts != 7 or input_cpol != 22):
        raise ValueError('H-wave reduction is limited to the audited sparse EP4 shape')
    wave_h = chunk_h // h_waves
    if wave_h % (group_parts * 256):
        raise ValueError('H-wave fragments must exactly cover each output stripe')
    if fused_rendezvous and (flag_offset <= 0 or flag_offset % 8):
        raise ValueError('Fused scatter requires aligned rank-ready flags')
    if arrival_bits not in (32, 64) or (arrival_bits == 32 and workers & (workers - 1)):
        raise ValueError('32-bit arrival wrap requires a power-of-two grid')
    state_entries = completion_state_size(workers, completion_group, padded_arrivals) if fused_rendezvous else 3
    threads = tile_m * h_waves * 32
    pitch = tile_m * chunk_h
    row_bytes = hidden * 2
    tile = (tile_m, chunk_h)

    @fx.struct
    class Storage:
        data: fx.Array[fx.BFloat16, pitch * ring_stages * task_buffers]
        live: fx.Array[fx.Int32, tile_m]

    ready_suffix = f"_ready_g{completion_group}b{arrival_bits}r{int(release_only)}a{int(padded_arrivals)}" if fused_rendezvous else ""

    @flyc.kernel(name=f"uniq_reduce_uc371_typed_gvs_nt_ilp_m{tile_m}h{chunk_h}hw{h_waves}g{group_parts}r{ring_stages}_p{task_buffers}_row{int(row_only)}{ready_suffix}",
                 known_block_size=(threads,1,1))
    def kernel(grouped: fx.Pointer, routes: fx.Pointer, arena: fx.Int64,
               counters: fx.Pointer, dev_comm: fx.Int64, sdma_epoch: fx.Pointer):
        wave = comm.wave_uniform_i32(fx.thread_idx.x // 32)
        wave_m = comm.wave_uniform_i32(wave // h_waves)
        wave_h_index = comm.wave_uniform_i32(wave % h_waves)
        lane = fx.thread_idx.x % 32
        storage = fx.SharedAllocator().allocate(Storage)
        data_storage = storage.data.peek()
        live_storage = storage.live.peek()
        data = data_storage.view(fx.make_layout((pitch * ring_stages * task_buffers,8),(1,1)))
        source = view(grouped, fx.BFloat16, unit_elems=8, unit_stride=1)
        route_map = view(routes)
        lds_copy = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
        window = cco.Window(arena)
        # Each task owns a different LDS output slot until all SYS stores
        # retire. A later task uses only VMEM input and its own DS bytes.
        for task_part in range_constexpr(task_buffers):
            # uc342: each 16-WG cohort visits adjacent token tiles for one
            # origin; rank rotation spreads peer traffic across the four ranks.
            # Every task still owns a private LDS slot until SYS retirement.
            cohort_size = 16
            cohort = fx.block_idx.x // cohort_size
            schedule_row = fx.block_idx.x % cohort_size
            tile_index = (cohort // world * cohort_size + schedule_row) * task_buffers + task_part
            task_id = tile_index * world + (cohort + rank) % world
            origin = task_id % world
            first_row = origin * tokens + task_id // world * tile_m
            row = first_row + wave_m
            # Each wave checks both adjacent rows in one ballot. This avoids
            # another LDS metadata exchange before deciding on the paired copy.
            mapped_lane = fx.Int32(-1)
            if lane < tile_m * route_k:
                mapped_lane = fx.Int32(load(route_map, first_row * route_k + lane))
            all_live_mask = fx.Int32(fx.rocdl.ballot(fx.Int32.ir_type, mapped_lane >= 0))
            live_mask = (all_live_mask >> (wave_m * route_k)) & ((1 << route_k) - 1)
            live_count = comm.wave_uniform_i32(fx.Int32(fx.ctpop(live_mask)))
            whole_live = comm.wave_uniform_i32(all_live_mask & ((1 << route_k) - 1)) != 0
            whole_live = whole_live & (comm.wave_uniform_i32((all_live_mask >> route_k) & ((1 << route_k) - 1)) != 0)
            if const_expr(not row_only):
                # Only one producer writes the row flag, even when H has several waves.
                if (wave_h_index == 0) & (lane == 0):
                    live_storage.ptr[wave_m] = live_count
                fx.rocdl.s_wait_dscnt(0)
                fx.gpu.barrier()
                observed = fx.Int32(live_storage.ptr[fx.min(lane,tile_m-1)])
                whole_mask = fx.Int32(fx.rocdl.ballot(fx.Int32.ir_type,
                    (lane < tile_m) & (observed > 0)))
                whole_live = comm.wave_uniform_i32(whole_mask) == (1 << tile_m) - 1
            dst_base = fx.Int64(window.lsa_ptr(origin, partial_offset))
            ptype = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Global,16)
            plane = fx.make_view(fx.inttoptr(ptype,dst_base + fx.Int64(rank*tokens)*row_bytes),
                fx.make_layout((tokens,hidden),(hidden,1)))
            box = data_storage.view(fx.make_layout((tile,ring_stages * task_buffers),((chunk_h,1),pitch)))
            whole_atom, whole_coordinates = fx.rocdl.cdna5.make_tiled_tdm_atom(
                fx.rocdl.TensorStore(cache_modifier=31),plane,
                fx.make_layout(tile,(chunk_h,1)),tile,num_warps=1)
            row_atom, row_coordinates = fx.rocdl.cdna5.make_tiled_tdm_atom(
                fx.rocdl.TensorStore(cache_modifier=31),plane,
                fx.make_layout(tile,(chunk_h,1)),tile,num_warps=tile_m)
            token_tile = task_id // world
            whole_s, whole_g = fx.rocdl.cdna5.tdm_partition(whole_atom,fx.Int32(0),
                fx.make_layout(1,1),box,
                fx.zipped_divide(whole_coordinates,tile)[None,(token_tile,None)])
            row_s, row_g = fx.rocdl.cdna5.tdm_partition(row_atom,wave_m,
                fx.make_layout(tile_m,1),box,
                fx.zipped_divide(row_coordinates,tile)[None,(token_tile,None)])
            for h_chunk in range_constexpr(hidden // chunk_h):
                # The reviewed geometries use a distinct LDS ring slot for every H
                # chunk. No slot is reused before the final SYS retirement.
                if live_count != 0:
                    for part_group in range_constexpr(wave_h // (group_parts*256)):
                        totals = [fx.Vector.filled(8,0.0,fx.Float32) for _ in range_constexpr(group_parts)]
                        for variant in range_constexpr(1,4):
                            if live_count == variant:
                                remaining = live_mask
                                first_values = [None for _ in range_constexpr(group_parts)]
                                for live in range_constexpr(variant):
                                    slot = fx.Int32(fx.cttz(remaining))
                                    mapped = fx.gpu.shuffle_idx(mapped_lane,slot + wave_m * route_k,32)
                                    remaining = remaining & (remaining-fx.Int32(1))
                                    values = []
                                    for part in range_constexpr(group_parts):
                                        within = (part_group*group_parts+part)*256 + lane*8
                                        values.append(_load_gvs_source(grouped,fx.Int32(mapped),h_chunk*chunk_h + wave_h_index*wave_h + within,hidden))
                                    fx.rocdl.sched_barrier(0)
                                    for part in range_constexpr(group_parts):
                                        if variant == 1:
                                            totals[part] = _ordered_add(totals[part],values[part],True)
                                        elif live == 0:
                                            first_values[part] = values[part]
                                        elif live == 1:
                                            totals[part] = _mix_first_bf16(first_values[part].bitcast(fx.Int32),
                                                                          values[part].bitcast(fx.Int32))
                                        else:
                                            totals[part] = _ordered_add(totals[part],values[part],True)
                        if live_count > 3:
                            remaining = live_mask
                            first_values = [None for _ in range_constexpr(group_parts)]
                            for live in range_constexpr(2):
                                slot = fx.Int32(fx.cttz(remaining))
                                mapped = fx.gpu.shuffle_idx(mapped_lane,slot + wave_m * route_k,32)
                                remaining = remaining & (remaining-fx.Int32(1))
                                values = []
                                for part in range_constexpr(group_parts):
                                    within = (part_group*group_parts+part)*256 + lane*8
                                    values.append(_load_gvs_source(grouped,fx.Int32(mapped),h_chunk*chunk_h + wave_h_index*wave_h + within,hidden))
                                for part in range_constexpr(group_parts):
                                    if live == 0:
                                        first_values[part] = values[part]
                                    else:
                                        totals[part] = _mix_first_bf16(first_values[part].bitcast(fx.Int32),
                                                                      values[part].bitcast(fx.Int32))
                            for _, state in range(fx.Int32(2),live_count,fx.Int32(1),init=[remaining]+totals):
                                slot = fx.Int32(fx.cttz(state[0]))
                                mapped = fx.gpu.shuffle_idx(mapped_lane,slot + wave_m * route_k,32)
                                next_state = [state[0] & (state[0]-fx.Int32(1))]
                                values = []
                                for part in range_constexpr(group_parts):
                                    within = (part_group*group_parts+part)*256 + lane*8
                                    values.append(_load_gvs_source(grouped,fx.Int32(mapped),h_chunk*chunk_h + wave_h_index*wave_h + within,hidden))
                                for part in range_constexpr(group_parts):
                                    next_state.append(_ordered_add(state[part+1],values[part],True))
                                reduced = yield next_state
                            totals = [reduced[part+1] for part in range_constexpr(group_parts)]
                        for part in range_constexpr(group_parts):
                            within = (part_group*group_parts+part)*256 + lane*8
                            fragment = fx.make_rmem_tensor(8,fx.BFloat16)
                            fragment.store(totals[part].to(fx.BFloat16))
                            offset = (task_part * ring_stages + h_chunk)*pitch + wave_m*chunk_h + wave_h_index*wave_h + within
                            fx.copy(lds_copy,fragment,fx.slice(data,(offset,None)))
                fx.rocdl.s_wait_dscnt(0)
                fx.gpu.barrier()
                # All H-wave producers have retired the current row's LDS writes.
                # Rows are disjoint from every previously issued SYS transfer.
                if const_expr(row_only):
                    if whole_live:
                        if wave == 0:
                            fx.copy(whole_atom,whole_s[None,task_part * ring_stages + h_chunk],whole_g[None,h_chunk])
                    else:
                        if (wave_h_index == 0) & (live_count != 0):
                            fx.copy(row_atom,row_s[None,task_part * ring_stages + h_chunk],row_g[None,h_chunk])
                else:
                    # TDM ignores EXEC; issuer and live predicates remain scalar.
                    if whole_live:
                        if wave == 0:
                            fx.copy(whole_atom,whole_s[None,task_part * ring_stages + h_chunk],whole_g[None,h_chunk])
                    else:
                        if (wave_h_index == 0) & (live_count != 0):
                            fx.copy(row_atom,row_s[None,task_part * ring_stages + h_chunk],row_g[None,h_chunk])
        fx.rocdl.s_wait_tensorcnt(0)
        fx.gpu.barrier()
        if const_expr(fused_rendezvous):
            retire_scatter_grid(arena, counters, rank, world, flag_offset,
                                workers, completion_group, arrival_bits,
                                release_only, padded_arrivals)

    @flyc.jit
    def run(grouped: fx.Pointer,routes: fx.Pointer,arena: fx.Int64,
            counters: fx.Pointer,dev_comm: fx.Int64,sdma_epoch: fx.Pointer,stream: fx.Stream):
        kernel(grouped,routes,arena,counters,dev_comm,sdma_epoch).launch(
            grid=(workers,),block=(threads,),stream=stream)
    run.compile_hints["llvm_options"]={"amdgpu-sched-strategy":"max-ilp"}
    run.scatter_ready_fused = bool(fused_rendezvous)
    run.completion_state_entries = state_entries
    run.scatter_completion_grid = workers
    run.scatter_completion_group = completion_group
    run.scatter_arrival_bits = arrival_bits
    run.scatter_completion_index = 16 if padded_arrivals else 3
    run.scatter_group_start = 32 if padded_arrivals else 4
    run.scatter_group_stride = 16 if padded_arrivals else 1
    return run
