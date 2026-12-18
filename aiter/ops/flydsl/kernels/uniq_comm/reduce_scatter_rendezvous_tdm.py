# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Ordered sparse reduction with disjoint H-wave producers and SYS TDM output."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
from .execution_extent import runtime_source_limit, runtime_width
from flydsl.expr import const_expr, range_constexpr

from aiter.ops.flydsl.kernels import communication_ops_utils as comm
from aiter.ops.flydsl.kernels.tensor_shim import buf_base_i64
from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_load as load
from aiter.ops.flydsl.kernels.tensor_shim import ptr_buf_tensor as view
from aiter.ops.flydsl.kernels.uniq_comm.execution_extent import check_extent, source_limit
from aiter.ops.flydsl.kernels.uniq_comm.bf16_reduce import (
    ordered_add as _ordered_add,
)
from aiter.ops.flydsl.kernels.uniq_comm.bf16_reduce import (
    packed_add_bf16,
)
from aiter.ops.flydsl.kernels.uniq_comm.combine_routed import _mix_first_bf16
from aiter.ops.flydsl.kernels.uniq_comm.rank_rendezvous import (
    completion_state_size,
    publish_scatter_epoch_parallel,
    retire_scatter_grid_parallel,
)


@flyc.jit
def retire_scatter_exact(
    arena: fx.Int64,
    counters: fx.Pointer,
    rank: fx.Constexpr[int],
    world: fx.Constexpr[int],
    flag_offset: fx.Constexpr[int],
    grid: fx.Int32,
):
    """The final completed WG resets arrivals before publishing real epochs.

    Every other WG exits immediately. Serial eager/graph invocation and the
    existing source-lifetime rendezvous prevent the next round entering early.
    Resetting after all grid arrivals removes the uint32 wrap/power-of-two
    restriction without introducing a resident grid barrier.
    """
    old = fx.Int32(0)
    ptype = fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 8)
    done = fx.inttoptr(ptype, fx.Int64(buf_base_i64(counters)) + 24)
    if fx.thread_idx.x == 0:
        old = fx.Int32(fx.atomic_add(
            done, fx.Int32(1), ordering=fx.AtomicOrdering.Release,
            syncscope=fx.rocdl.SyncScope.AgentOneAs,
        ))
    elected = fx.gpu.shuffle_idx(old, fx.Int32(0), 32)
    if elected == grid - 1:
        comm.fence_agent_acquire()
        if fx.thread_idx.x == 0:
            fx.atomic_add(
                done, fx.Int32(-grid), ordering=fx.AtomicOrdering.Release,
                syncscope=fx.rocdl.SyncScope.AgentOneAs,
            )
        publish_scatter_epoch_parallel(arena, counters, rank, world, flag_offset)


@flyc.jit
def _route_from_lane(values: fx.Int32, slot: fx.Int32):
    # This lane select is wave-uniform. The stable fx.gpu.shuffle_idx emits
    # DS_BPERMUTE + S_WAIT_DSCNT in the audited H7 ISA; the public ROCDL wrapper
    # emits V_READLANE_B32 directly (CDNA5 ISA 15.14 p638). The accepted three-
    # round profile improves the complete fused kernel by 0.815502%.
    return fx.Int32(
        fx.rocdl.readlane(fx.Int32.ir_type, values, comm.wave_uniform_i32(slot))
    )


@flyc.jit
def _load_gvs_source(
    grouped: fx.Pointer, mapped: fx.Int32, column: fx.Int32, hidden: fx.Constexpr[int]
):
    # Typed generic loads let LLVM model LOADcnt retirement. Force only the
    # source row uniform; columns retain their exact per-lane eight-BF16 ABI.
    # CDNA5 ISA 10.5 permits SGPR base plus u32 VADDR byte offset (GVS).
    base = fx.Int64(buf_base_i64(grouped)) + fx.Int64(comm.wave_uniform_i32(mapped)) * (
        hidden * 2
    )
    ptype = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Global, 16)
    pointer = fx.inttoptr(ptype, base) + column
    return fx.generic_load(pointer, count=8, nontemporal=True)


def build_reduce_scatter_rendezvous(
    *, rank, world, tokens, hidden, route_k, partial_offset, flag_offset, source_rows,
    token_capacity=None, token_counts=None, reset_completion=False, runtime_extent=False
):
    """EP4/T>=4096/H7168 profile, including scatter-ready completion."""
    if (
        (world, hidden, route_k) not in ((4, 7168, 8), (4, 5120, 6))
        or tokens < 4096
        or not 0 <= rank < world
    ):
        raise ValueError("Unsupported EP4 fused-scatter profile")
    physical_tokens, source_counts = check_extent(tokens, token_capacity, token_counts, world)
    if flag_offset <= 0 or flag_offset % 8 or partial_offset % 16:
        raise ValueError("Fused scatter needs aligned partials and ready flags")
    if not 0 < source_rows <= 0x7FFFFFFF:
        raise ValueError("Routed row indices must fit the signed int32 route ABI")
    h_waves = hidden // 1024
    tile_m, chunk_h, group_parts, ring_stages = 1, hidden, 4, 1
    wave_h = chunk_h // h_waves
    small_tokens = tokens in (4096, 6144)
    # Accepted small-token grids need no empty WG. Other token counts
    # retain the original wrap-safe power-of-two arrival election.
    workers, task_buffers, cohort_size = (
        (world * ((tokens + 127) // 128 * 128) if small_tokens
         else 1 << (world * tokens - 1).bit_length()),
        1,
        128,
    )
    output_cpol = 31
    fused_rendezvous, completion_group, arrival_bits = True, 0, 32
    padded_arrivals = False
    state_entries = completion_state_size(workers, completion_group)
    threads = tile_m * h_waves * 32
    pitch = tile_m * chunk_h
    row_bytes = hidden * 2
    tile = (tile_m, chunk_h)

    @fx.struct
    class Storage:
        data: fx.Array[fx.BFloat16, pitch * ring_stages * task_buffers]
        live: fx.Array[fx.Int32, tile_m]

    @flyc.kernel(
        name=(f"uniq_reduce_scatter_exact_m1hw{h_waves}g4_readlane" if small_tokens
              else f"uniq_reduce_scatter_ready_m1hw{h_waves}g4_readlane"),
        known_block_size=(threads, 1, 1),
    )
    def kernel(
        grouped: fx.Pointer,
        routes: fx.Pointer,
        arena: fx.Int64,
        counters: fx.Pointer,
        dev_comm: fx.Int64,
        sdma_epoch: fx.Pointer,
        n0: fx.Int32, n1: fx.Int32, n2: fx.Int32, n3: fx.Int32, grid: fx.Int32,
    ):
        wave = comm.wave_uniform_i32(fx.thread_idx.x // 32)
        wave_m = comm.wave_uniform_i32(wave // h_waves)
        wave_h_index = comm.wave_uniform_i32(wave % h_waves)
        lane = fx.thread_idx.x % 32
        storage = fx.SharedAllocator().allocate(Storage)
        data_storage = storage.data.peek()
        _live_storage = storage.live.peek()
        data = data_storage.view(
            fx.make_layout((pitch * ring_stages * task_buffers, 8), (1, 1))
        )
        _source = view(grouped, fx.BFloat16, unit_elems=8, unit_stride=1)
        route_map = view(routes)
        lds_copy = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
        window = cco.Window(arena)
        # Each task owns a different LDS output slot until all SYS stores
        # retire. A later task uses only VMEM input and its own DS bytes.
        for task_part in range_constexpr(task_buffers):
            # uc342: each 16-WG cohort visits adjacent token tiles for one
            # origin; rank rotation spreads peer traffic across the four ranks.
            # Every task still owns a private LDS slot until SYS retirement.
            cohort = fx.block_idx.x // cohort_size
            schedule_row = fx.block_idx.x % cohort_size
            tile_index = (
                cohort // world * cohort_size + schedule_row
            ) * task_buffers + task_part
            task_id = tile_index * world + (cohort + rank) % world
            origin = task_id % world
            first_row = origin * physical_tokens + task_id // world * tile_m
            # Each wave checks both adjacent rows in one ballot. This avoids
            # another LDS metadata exchange before deciding on the paired copy.
            mapped_lane = fx.Int32(-1)
            limit = (runtime_source_limit(origin, n0, n1, n2, n3)
                     if const_expr(runtime_extent) else source_limit(origin, source_counts))
            valid_task = (
                fx.Boolean(True)
                if const_expr(not runtime_extent and workers == world * tokens)
                else tile_index < (runtime_width(n0, n1, n2, n3) if const_expr(runtime_extent) else fx.Int32(tokens))
            )
            valid_task = valid_task & (tile_index < limit)
            if (lane < tile_m * route_k) & valid_task:
                mapped_lane = fx.Int32(load(route_map, first_row * route_k + lane))
            all_live_mask = fx.Int32(
                fx.rocdl.ballot(fx.Int32.ir_type, mapped_lane >= 0)
            )
            live_mask = (all_live_mask >> (wave_m * route_k)) & ((1 << route_k) - 1)
            live_count = comm.wave_uniform_i32(fx.Int32(fx.ctpop(live_mask)))
            whole_live = live_count >= 0
            for paired_row in range_constexpr(tile_m):
                whole_live = whole_live & (
                    comm.wave_uniform_i32(
                        (all_live_mask >> (paired_row * route_k)) & ((1 << route_k) - 1)
                    )
                    != 0
                )
            dst_base = fx.Int64(window.lsa_ptr(origin, partial_offset))
            ptype = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Global, 16)
            plane = fx.make_view(
                fx.inttoptr(ptype, dst_base + fx.Int64(rank * physical_tokens) * row_bytes),
                fx.make_layout((physical_tokens, hidden), (hidden, 1)),
            )
            box = data_storage.view(
                fx.make_layout(
                    (tile, ring_stages * task_buffers), ((chunk_h, 1), pitch)
                )
            )
            whole_atom, whole_coordinates = fx.rocdl.cdna5.make_tiled_tdm_atom(
                fx.rocdl.TensorStore(cache_modifier=output_cpol),
                plane,
                fx.make_layout(tile, (chunk_h, 1)),
                tile,
                num_warps=1,
            )
            row_atom, row_coordinates = fx.rocdl.cdna5.make_tiled_tdm_atom(
                fx.rocdl.TensorStore(cache_modifier=output_cpol),
                plane,
                fx.make_layout(tile, (chunk_h, 1)),
                tile,
                num_warps=tile_m,
            )
            token_tile = task_id // world
            whole_s, whole_g = fx.rocdl.cdna5.tdm_partition(
                whole_atom,
                fx.Int32(0),
                fx.make_layout(1, 1),
                box,
                fx.zipped_divide(whole_coordinates, tile)[None, (token_tile, None)],
            )
            _row_s, _row_g = fx.rocdl.cdna5.tdm_partition(
                row_atom,
                wave_m,
                fx.make_layout(tile_m, 1),
                box,
                fx.zipped_divide(row_coordinates, tile)[None, (token_tile, None)],
            )
            for h_chunk in range_constexpr(hidden // chunk_h):
                # The reviewed geometries use a distinct LDS ring slot for every H
                # chunk. No slot is reused before the final SYS retirement.
                if live_count != 0:
                    for part_group in range_constexpr(wave_h // (group_parts * 256)):
                        outputs = [
                            fx.Vector.filled(8, 0.0, fx.BFloat16)
                            for _ in range_constexpr(group_parts)
                        ]
                        if live_count == 2:
                            remaining = live_mask
                            loaded = []
                            for live in range_constexpr(2):
                                slot = fx.Int32(fx.cttz(remaining))
                                mapped = _route_from_lane(
                                    mapped_lane, slot + wave_m * route_k
                                )
                                remaining = remaining & (remaining - fx.Int32(1))
                                values = []
                                for part in range_constexpr(group_parts):
                                    within = (
                                        part_group * group_parts + part
                                    ) * 256 + lane * 8
                                    values.append(
                                        _load_gvs_source(
                                            grouped,
                                            fx.Int32(mapped),
                                            h_chunk * chunk_h
                                            + wave_h_index * wave_h
                                            + within,
                                            hidden,
                                        )
                                    )
                                loaded.append(values)
                            fx.rocdl.sched_barrier(0)
                            for part in range_constexpr(group_parts):
                                outputs[part] = packed_add_bf16(
                                    loaded[0][part], loaded[1][part]
                                )
                        ordered_live = live_count >= 3
                        ordered_live = ordered_live | (live_count == 1)
                        if ordered_live:
                            totals = [
                                fx.Vector.filled(8, 0.0, fx.Float32)
                                for _ in range_constexpr(group_parts)
                            ]
                            for variant in range_constexpr(1, 4):
                                if live_count == variant:
                                    remaining = live_mask
                                    first_values = [
                                        None for _ in range_constexpr(group_parts)
                                    ]
                                    for live in range_constexpr(variant):
                                        slot = fx.Int32(fx.cttz(remaining))
                                        mapped = _route_from_lane(
                                            mapped_lane, slot + wave_m * route_k
                                        )
                                        remaining = remaining & (
                                            remaining - fx.Int32(1)
                                        )
                                        values = []
                                        for part in range_constexpr(group_parts):
                                            within = (
                                                part_group * group_parts + part
                                            ) * 256 + lane * 8
                                            values.append(
                                                _load_gvs_source(
                                                    grouped,
                                                    fx.Int32(mapped),
                                                    h_chunk * chunk_h
                                                    + wave_h_index * wave_h
                                                    + within,
                                                    hidden,
                                                )
                                            )
                                        fx.rocdl.sched_barrier(0)
                                        for part in range_constexpr(group_parts):
                                            if variant == 1:
                                                totals[part] = _ordered_add(
                                                    totals[part], values[part], True
                                                )
                                            elif live == 0:
                                                first_values[part] = values[part]
                                            elif live == 1:
                                                totals[part] = _mix_first_bf16(
                                                    first_values[part].bitcast(
                                                        fx.Int32
                                                    ),
                                                    values[part].bitcast(fx.Int32),
                                                )
                                            else:
                                                totals[part] = _ordered_add(
                                                    totals[part], values[part], True
                                                )
                            if live_count > 3:
                                remaining = live_mask
                                first_values = [
                                    None for _ in range_constexpr(group_parts)
                                ]
                                for live in range_constexpr(2):
                                    slot = fx.Int32(fx.cttz(remaining))
                                    mapped = _route_from_lane(
                                        mapped_lane, slot + wave_m * route_k
                                    )
                                    remaining = remaining & (remaining - fx.Int32(1))
                                    values = []
                                    for part in range_constexpr(group_parts):
                                        within = (
                                            part_group * group_parts + part
                                        ) * 256 + lane * 8
                                        values.append(
                                            _load_gvs_source(
                                                grouped,
                                                fx.Int32(mapped),
                                                h_chunk * chunk_h
                                                + wave_h_index * wave_h
                                                + within,
                                                hidden,
                                            )
                                        )
                                    for part in range_constexpr(group_parts):
                                        if live == 0:
                                            first_values[part] = values[part]
                                        else:
                                            totals[part] = _mix_first_bf16(
                                                first_values[part].bitcast(fx.Int32),
                                                values[part].bitcast(fx.Int32),
                                            )
                                for _, state in range(
                                    fx.Int32(2),
                                    live_count,
                                    fx.Int32(1),
                                    init=[remaining] + totals,
                                ):
                                    slot = fx.Int32(fx.cttz(state[0]))
                                    mapped = _route_from_lane(
                                        mapped_lane, slot + wave_m * route_k
                                    )
                                    next_state = [state[0] & (state[0] - fx.Int32(1))]
                                    values = []
                                    for part in range_constexpr(group_parts):
                                        within = (
                                            part_group * group_parts + part
                                        ) * 256 + lane * 8
                                        values.append(
                                            _load_gvs_source(
                                                grouped,
                                                fx.Int32(mapped),
                                                h_chunk * chunk_h
                                                + wave_h_index * wave_h
                                                + within,
                                                hidden,
                                            )
                                        )
                                    for part in range_constexpr(group_parts):
                                        next_state.append(
                                            _ordered_add(
                                                state[part + 1], values[part], True
                                            )
                                        )
                                    reduced = yield next_state
                                totals = [
                                    reduced[part + 1]
                                    for part in range_constexpr(group_parts)
                                ]
                            for part in range_constexpr(group_parts):
                                outputs[part] = totals[part].to(fx.BFloat16)
                        for part in range_constexpr(group_parts):
                            within = (part_group * group_parts + part) * 256 + lane * 8
                            fragment = fx.make_rmem_tensor(8, fx.BFloat16)
                            fragment.store(outputs[part])
                            offset = (
                                (task_part * ring_stages + h_chunk) * pitch
                                + wave_m * chunk_h
                                + wave_h_index * wave_h
                                + within
                            )
                            fx.copy(lds_copy, fragment, fx.slice(data, (offset, None)))
                fx.rocdl.s_wait_dscnt(0)
                fx.gpu.barrier()
                # Every producer has retired its LDS writes and joined the
                # WG barrier above. Only wave0 issues any global TDM output.
                # Other waves own no outstanding output after this boundary.
                if wave == 0:
                    if whole_live:
                        fx.copy(whole_atom, whole_s[None, 0], whole_g[None, 0])
                    else:
                        for copy_row in range_constexpr(tile_m):
                            row_live = (
                                comm.wave_uniform_i32(
                                    (all_live_mask >> (copy_row * route_k))
                                    & ((1 << route_k) - 1)
                                )
                                != 0
                            )
                            if row_live:
                                copy_s, copy_g = fx.rocdl.cdna5.tdm_partition(
                                    row_atom,
                                    fx.Int32(copy_row),
                                    fx.make_layout(tile_m, 1),
                                    box,
                                    fx.zipped_divide(row_coordinates, tile)[
                                        None, (token_tile, None)
                                    ],
                                )
                                fx.copy(row_atom, copy_s[None, 0], copy_g[None, 0])
        if wave == 0:
            # Shader Guide 4.10.1: only this wave issued TDM, so its explicit
            # SYS retirement covers all WG output. The prior producer barrier
            # already carries all other waves' LDS writes to this issuer.
            fx.rocdl.s_wait_tensorcnt(0)
            if const_expr(runtime_extent or reset_completion or small_tokens):
                retire_scatter_exact(
                    arena, counters, rank, world, flag_offset, grid
                )
            else:
                retire_scatter_grid_parallel(
                    arena, counters, rank, world, flag_offset, grid
                )

    @flyc.jit
    def run(
        grouped: fx.Pointer,
        routes: fx.Pointer,
        arena: fx.Int64,
        counters: fx.Pointer,
        dev_comm: fx.Int64,
        sdma_epoch: fx.Pointer,
        stream: fx.Stream,
    ):
        kernel(grouped, routes, arena, counters, dev_comm, sdma_epoch,
               fx.Int32(source_counts[0]), fx.Int32(source_counts[1]),
               fx.Int32(source_counts[2]), fx.Int32(source_counts[3]), fx.Int32(workers)).launch(
            grid=(workers,), block=(threads,), stream=stream
        )


    @flyc.jit
    def run_runtime(
        grouped: fx.Pointer,
        routes: fx.Pointer,
        arena: fx.Int64,
        counters: fx.Pointer,
        dev_comm: fx.Int64,
        sdma_epoch: fx.Pointer,
        n0: fx.Int32, n1: fx.Int32, n2: fx.Int32, n3: fx.Int32, stream: fx.Stream,
    ):
        kernel(grouped, routes, arena, counters, dev_comm, sdma_epoch,
               n0, n1,
               n2, n3, world * ((runtime_width(n0, n1, n2, n3) + cohort_size - 1) // cohort_size * cohort_size)).launch(
            grid=(world * ((runtime_width(n0, n1, n2, n3) + cohort_size - 1) // cohort_size * cohort_size),), block=(threads,), stream=stream
        )

    run = run_runtime if runtime_extent else run

    run.compile_hints["llvm_options"] = {"amdgpu-sched-strategy": "max-ilp"}
    run.scatter_ready_fused = bool(fused_rendezvous)
    run.completion_state_entries = state_entries
    run.scatter_completion_grid = workers
    run.scatter_completion_group = completion_group
    run.scatter_arrival_bits = arrival_bits
    run.scatter_completion_reset = reset_completion or small_tokens
    run.scatter_completion_index = 16 if padded_arrivals else 3
    run.scatter_group_start = 32 if padded_arrivals else 4
    run.scatter_group_stride = 16 if padded_arrivals else 1
    return run
