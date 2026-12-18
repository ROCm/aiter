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
    single_add_bf16,
)
from aiter.ops.flydsl.kernels.uniq_comm.combine_routed import _mix_first_bf16
from aiter.ops.flydsl.kernels.uniq_comm.gemm_common_gfx1250 import prefetch_kernel_code
from aiter.ops.flydsl.kernels.uniq_comm.lossless_scatter_codec import (
    encode_block,
    store_codec_metadata,
    store_codec_prefix,
    store_local_raw_tail,
)
from aiter.ops.flydsl.kernels.uniq_comm.rank_rendezvous import (
    completion_state_size,
    retire_scatter_grid_parallel,
)
from aiter.ops.flydsl.kernels.uniq_comm.reduce_scatter_rendezvous_tdm import (
    retire_scatter_exact,
)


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
    grouped: fx.Pointer,
    mapped: fx.Int32,
    column: fx.Int32,
    hidden: fx.Constexpr[int],
    source_nt: fx.Constexpr[bool],
    source_cpol: fx.Constexpr[int],
):
    # Typed generic loads let LLVM model LOADcnt retirement. Force only the
    # source row uniform; columns retain their exact per-lane eight-BF16 ABI.
    # CDNA5 ISA 10.5 permits SGPR base plus u32 VADDR byte offset (GVS).
    base = fx.Int64(buf_base_i64(grouped)) + fx.Int64(comm.wave_uniform_i32(mapped)) * (
        hidden * 2
    )
    ptype = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Global, 16)
    pointer = fx.inttoptr(ptype, base) + column
    if const_expr(source_cpol >= 0):
        # The descriptor is narrowed to the same wave-uniform source row.
        # Shader Guide 4.2.1 Table19 defines the near/far hint variants.
        source = view(base, fx.Int32, unit_elems=4, unit_stride=1)
        result = load(
            source, column // 2, fx.Int32, 4, cache_modifier=source_cpol
        ).bitcast(fx.BFloat16)
    else:
        result = fx.generic_load(pointer, count=8, nontemporal=source_nt)
    return result


@flyc.jit
def store_contiguous_run(
    lds: fx.Pointer,
    remote: fx.Int64,
    source_offset: fx.Int32,
    first_row: fx.Int32,
    hidden: fx.Constexpr[int],
    length: fx.Constexpr[int],
    output_cpol: fx.Constexpr[int],
):
    # Both views name the same exact contiguous rows. The destination view
    # starts at the real origin slot, so length3 needs no padded fourth row.
    # Pointer.view is the typed LDS API; only SYS TensorStore is used.
    tile = (length, hidden)
    ptype = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Global, 16)
    plane = fx.make_view(
        fx.inttoptr(ptype, remote + fx.Int64(first_row) * (hidden * 2)),
        fx.make_layout(tile, (hidden, 1)),
    )
    box = (lds + source_offset).view(
        fx.make_layout(
            (tile, 1),
            ((hidden, 1), length * hidden),
        )
    )
    atom, coordinates = fx.rocdl.cdna5.make_tiled_tdm_atom(
        fx.rocdl.TensorStore(cache_modifier=output_cpol),
        plane,
        fx.make_layout(tile, (hidden, 1)),
        tile,
        num_warps=1,
    )
    source, target = fx.rocdl.cdna5.tdm_partition(
        atom,
        fx.Int32(0),
        fx.make_layout(1, 1),
        box,
        fx.zipped_divide(coordinates, tile)[None, (fx.Int32(0), None)],
    )
    fx.copy(atom, source[None, 0], target[None, 0])


def build_reduce_scatter_rendezvous(
    *,
    rank,
    world,
    tokens,
    hidden,
    route_k,
    partial_offset,
    flag_offset,
    source_rows,
    staging_offset,
    metadata_offset,
    fixed_exponent=0,
    tile_m=4,
    task_buffers=1,
    h_waves=2,
    group_parts=2,
    cohort_size=64,
    arrival_group=0,
    dense_tile=False,
    fast_single=False,
    prefetch_three=False,
    per_row_routes=False,
    source_nt=True,
    relaxed_arrival=False,
    single_lane_arrival=False,
    output_policy=31,
    source_cpol=-1,
    token_capacity=None,
    token_counts=None,
    reset_completion=False,
    runtime_extent=False,
):
    """Validated lossless BF16 scatter with the existing source-lifetime rendezvous."""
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
    if (tile_m, h_waves, group_parts, cohort_size) != (4, 2, 2, 64):
        raise ValueError("Lossless scatter requires M4/H-waves2/group_parts2/cohort64")

    # The accepted small-token profile preserves the M4 wire ABI and
    # the original exact-grid completion and source-lifetime protocol.
    if 4096 <= tokens < 6144:
        if hidden == 5120:
            h_waves, group_parts, cohort_size = 2, 5, 128
        else:
            h_waves, group_parts, cohort_size = 4, 7, 64
    if hidden == 5120 and 8192 < tokens < 16384 and tokens not in (4096, 6144, 8192, 16384):
        h_waves, group_parts = 2, 5
    if hidden == 5120 and 11264 <= tokens < 16384 and tokens not in (4096, 6144, 8192, 16384):
        cohort_size = 16
        source_cpol = 4
    if hidden == 5120 and 11264 <= tokens < 16384 and tokens not in (4096, 6144, 8192, 16384):
        fast_single, prefetch_three = False, True
    if arrival_group or relaxed_arrival or single_lane_arrival:
        raise ValueError(
            "Lossless scatter requires the release/last-WG completion path"
        )
    if per_row_routes and not dense_tile:
        raise ValueError(
            "Per-row metadata currently requires complete initialized output tiles"
        )
    if task_buffers != 1 or dense_tile or per_row_routes or output_policy != 31:
        raise ValueError(
            "Lossless codec uses exact sparse SYS rows and one private tile"
        )
    if fixed_exponent not in range(0, 255):  # noqa: PIE808
        raise ValueError("BF16 normal exponent bound")
    chunk_h, ring_stages = hidden, 1
    if hidden % h_waves:
        raise ValueError("Candidate must cover every complete H tile")
    if (hidden // h_waves) % (group_parts * 256) or (
        not per_row_routes and tile_m * route_k > 32
    ):
        raise ValueError("Invalid H coverage or route ballot")
    wave_h = chunk_h // h_waves
    # Complete peer cohorts cover a partial final tile without dropping rows.
    # Non-power-of-two grids reset exact arrivals before publishing real epochs.
    row_tiles = (tokens + tile_m - 1) // tile_m
    workers = world * ((row_tiles + cohort_size - 1) // cohort_size * cohort_size)
    small_tokens = tokens in (4096, 6144) or bool(workers & (workers - 1))
    if arrival_group and (
        arrival_group & (arrival_group - 1) or workers % arrival_group
    ):
        raise ValueError("Arrival groups must divide the exact power-of-two grid")
    if output_policy not in range(24, 32) or (relaxed_arrival and arrival_group):
        raise ValueError(
            "Drained arrivals require SYS output and the exact grid election"
        )
    fused_rendezvous, completion_group, arrival_bits = True, 0, 32
    padded_arrivals = False
    state_entries = completion_state_size(workers, arrival_group)
    threads = tile_m * h_waves * 32
    pitch = tile_m * chunk_h

    @fx.struct
    class Storage:
        data: fx.Array[fx.BFloat16, pitch * ring_stages * task_buffers]
        metadata: fx.Array[fx.Int32, tile_m * 32]

    @flyc.kernel(
        name=f"uniq_reduce_scatter_lossless_e{fixed_exponent}_r{int(relaxed_arrival)}a{int(single_lane_arrival)}o{output_policy}s{source_cpol + 1}_m{tile_m}tb{task_buffers}hw{h_waves}g{group_parts}c{cohort_size}d{int(dense_tile)}f{int(fast_single)}p{int(prefetch_three)}r{int(per_row_routes)}nt{int(source_nt)}",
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
        prefetch_kernel_code(threads // 32, prefetch_prologue=True)
        wave = comm.wave_uniform_i32(fx.thread_idx.x // 32)
        wave_m = comm.wave_uniform_i32(wave // h_waves)
        wave_h_index = comm.wave_uniform_i32(wave % h_waves)
        lane = fx.thread_idx.x % 32
        storage = fx.SharedAllocator().allocate(Storage)
        data_storage = storage.data.peek()
        meta_storage = storage.metadata.peek()
        if (wave_h_index == 0) & (lane >= hidden // 256):
            fx.generic_store(
                fx.Pointer(meta_storage.ptr) + wave_m * 32 + lane, fx.Int32(0)
            )
        _source = view(grouped, fx.BFloat16, unit_elems=8, unit_stride=1)
        route_map = view(routes)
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
                else tile_index * tile_m < (runtime_width(n0, n1, n2, n3) if const_expr(runtime_extent) else fx.Int32(tokens))
            )
            valid_task = valid_task & (tile_index * tile_m < limit)
            if const_expr(per_row_routes):
                if (lane < route_k) & valid_task:
                    mapped_lane = fx.Int32(
                        load(route_map, (first_row + wave_m) * route_k + lane)
                    )
            else:
                valid_route = (lane < tile_m * route_k) & valid_task
                if const_expr(runtime_extent or any(n % tile_m for n in source_counts) or any(n != tokens for n in source_counts)):
                    valid_route = valid_route & (
                        tile_index * tile_m + lane // route_k < limit
                    )
                if valid_route:
                    mapped_lane = fx.Int32(load(route_map, first_row * route_k + lane))
            all_live_mask = fx.Int32(
                fx.rocdl.ballot(fx.Int32.ir_type, mapped_lane >= 0)
            )
            lane_base = fx.Int32(0) if const_expr(per_row_routes) else wave_m * route_k
            live_mask = (all_live_mask >> lane_base) & ((1 << route_k) - 1)
            live_count = comm.wave_uniform_i32(fx.Int32(fx.ctpop(live_mask)))
            whole_live = live_count >= 0
            for paired_row in range_constexpr(tile_m):
                whole_live = whole_live & (
                    comm.wave_uniform_i32(
                        (all_live_mask >> (paired_row * route_k)) & ((1 << route_k) - 1)
                    )
                    != 0
                )
            if const_expr(dense_tile):
                # Every producer initializes even empty rows before the WG barrier.
                # Extra zero partials are ignored by the final combine route mask.
                whole_live = fx.Boolean(True)
            dst_base = fx.Int64(window.lsa_ptr(origin, staging_offset))
            metadata_base = fx.Int64(window.lsa_ptr(origin, metadata_offset))
            token_tile = task_id // world
            for h_chunk in range_constexpr(hidden // chunk_h):
                # The reviewed geometries use a distinct LDS ring slot for every H
                # chunk. No slot is reused before the final SYS retirement.
                if live_count != 0:
                    for part_group in range_constexpr(wave_h // (group_parts * 256)):
                        outputs = [
                            fx.Vector.filled(8, 0.0, fx.BFloat16)
                            for _ in range_constexpr(group_parts)
                        ]
                        if const_expr(fast_single):  # noqa: SIM102
                            if live_count == 1:
                                slot = fx.Int32(fx.cttz(live_mask))
                                mapped = _route_from_lane(mapped_lane, slot + lane_base)
                                for part in range_constexpr(group_parts):
                                    within = (
                                        part_group * group_parts + part
                                    ) * 256 + lane * 8
                                    values = _load_gvs_source(
                                        grouped,
                                        mapped,
                                        h_chunk * chunk_h
                                        + wave_h_index * wave_h
                                        + within,
                                        hidden,
                                        source_nt,
                                        source_cpol,
                                    )
                                    outputs[part] = single_add_bf16(values)
                        if const_expr(prefetch_three):  # noqa: SIM102
                            if live_count == 3:
                                remaining = live_mask
                                prefetched = []
                                for live in range_constexpr(3):
                                    slot = fx.Int32(fx.cttz(remaining))
                                    mapped = _route_from_lane(
                                        mapped_lane, slot + lane_base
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
                                                mapped,
                                                h_chunk * chunk_h
                                                + wave_h_index * wave_h
                                                + within,
                                                hidden,
                                                source_nt,
                                                source_cpol,
                                            )
                                        )
                                    prefetched.append(values)
                                fx.rocdl.sched_barrier(0)
                                for part in range_constexpr(group_parts):
                                    total = _mix_first_bf16(
                                        prefetched[0][part].bitcast(fx.Int32),
                                        prefetched[1][part].bitcast(fx.Int32),
                                    )
                                    total = _ordered_add(
                                        total, prefetched[2][part], True
                                    )
                                    outputs[part] = total.to(fx.BFloat16)
                        if live_count == 2:
                            remaining = live_mask
                            loaded = []
                            for live in range_constexpr(2):
                                slot = fx.Int32(fx.cttz(remaining))
                                mapped = _route_from_lane(mapped_lane, slot + lane_base)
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
                                            source_nt,
                                            source_cpol,
                                        )
                                    )
                                loaded.append(values)
                            fx.rocdl.sched_barrier(0)
                            for part in range_constexpr(group_parts):
                                outputs[part] = packed_add_bf16(
                                    loaded[0][part], loaded[1][part]
                                )
                        ordered_live = (
                            (live_count > 3)
                            if const_expr(prefetch_three)
                            else live_count >= 3
                        )
                        if const_expr(not fast_single):
                            ordered_live = ordered_live | (live_count == 1)
                        if ordered_live:
                            totals = [
                                fx.Vector.filled(8, 0.0, fx.Float32)
                                for _ in range_constexpr(group_parts)
                            ]
                            for variant in range_constexpr(3 if fast_single else 1, 4):
                                if live_count == variant:
                                    remaining = live_mask
                                    first_values = [
                                        None for _ in range_constexpr(group_parts)
                                    ]
                                    for live in range_constexpr(variant):
                                        slot = fx.Int32(fx.cttz(remaining))
                                        mapped = _route_from_lane(
                                            mapped_lane, slot + lane_base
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
                                                    source_nt,
                                                    source_cpol,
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
                                        mapped_lane, slot + lane_base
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
                                                source_nt,
                                                source_cpol,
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
                                        mapped_lane, slot + lane_base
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
                                                source_nt,
                                                source_cpol,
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
                            block = (
                                wave_h_index * (wave_h // 256)
                                + part_group * group_parts
                                + part
                            )
                            encode_block(
                                outputs[part],
                                fx.Pointer(data_storage.ptr),
                                fx.Pointer(meta_storage.ptr),
                                wave_m,
                                block,
                                lane,
                                hidden,
                                tile_m,
                                (origin == rank).select(fx.Int32(1), fx.Int32(0)),
                                fixed_exponent,
                            )
                else:
                    for part_group in range_constexpr(wave_h // (group_parts * 256)):
                        for part in range_constexpr(group_parts):
                            block = (
                                wave_h_index * (wave_h // 256)
                                + part_group * group_parts
                                + part
                            )
                            if lane == 0:
                                fx.generic_store(
                                    fx.Pointer(meta_storage.ptr) + wave_m * 32 + block,
                                    fx.Int32(512),
                                )
                fx.rocdl.s_wait_dscnt(0)
                fx.gpu.barrier()
                # Every producer has retired its LDS writes and joined the
                # WG barrier above. Only wave0 issues any global TDM output.
                # Other waves own no outstanding output after this boundary.
                emit_output = (wave == 0) & valid_task
                if emit_output:
                    # Every block's metadata is initialized, including absent
                    # rows and the reserved dwords. All stores remain SYS.
                    if const_expr(runtime_extent or any(n % tile_m for n in source_counts) or any(n != tokens for n in source_counts)):
                        # Only the final partial tile needs individual rows.
                        # Complete M4 tiles retain one contiguous metadata store.
                        if token_tile * tile_m + tile_m <= limit:
                            store_codec_metadata(
                                fx.Pointer(meta_storage.ptr),
                                metadata_base,
                                fx.Int32(rank * physical_tokens + token_tile * tile_m),
                                tile_m,
                            )
                        else:
                            for copy_row in range_constexpr(tile_m):
                                if token_tile * tile_m + copy_row < limit:
                                    store_codec_metadata(
                                        fx.Pointer(meta_storage.ptr) + copy_row * 32,
                                        metadata_base,
                                        fx.Int32(
                                            rank * physical_tokens + token_tile * tile_m + copy_row
                                        ),
                                        1,
                                    )
                    else:
                        store_codec_metadata(
                            fx.Pointer(meta_storage.ptr),
                            metadata_base,
                            fx.Int32(rank * physical_tokens + token_tile * tile_m),
                            tile_m,
                        )
                    if whole_live:
                        store_codec_prefix(
                            fx.Pointer(data_storage.ptr),
                            dst_base,
                            fx.Int32(0),
                            fx.Int32(rank * physical_tokens + token_tile * tile_m),
                            hidden,
                            tile_m,
                        )
                    else:
                        for copy_row in range_constexpr(tile_m):
                            live = (
                                comm.wave_uniform_i32(
                                    (all_live_mask >> (copy_row * route_k))
                                    & ((1 << route_k) - 1)
                                )
                                != 0
                            )
                            if live:
                                store_codec_prefix(
                                    fx.Pointer(data_storage.ptr),
                                    dst_base,
                                    fx.Int32(copy_row),
                                    fx.Int32(
                                        rank * physical_tokens + token_tile * tile_m + copy_row
                                    ),
                                    hidden,
                                    1,
                                )
                    if origin == rank:
                        # No inter-rank byte savings are possible on this path.
                        # All live local blocks are raw, so one larger tail
                        # store replaces twenty per-block descriptors per row.
                        if whole_live:
                            store_local_raw_tail(
                                fx.Pointer(data_storage.ptr),
                                dst_base,
                                fx.Int32(0),
                                fx.Int32(rank * physical_tokens + token_tile * tile_m),
                                hidden,
                                tile_m,
                                tile_m,
                            )
                        else:
                            for copy_row in range_constexpr(tile_m):
                                live = (
                                    comm.wave_uniform_i32(
                                        (all_live_mask >> (copy_row * route_k))
                                        & ((1 << route_k) - 1)
                                    )
                                    != 0
                                )
                                if live:
                                    store_local_raw_tail(
                                        fx.Pointer(data_storage.ptr),
                                        dst_base,
                                        fx.Int32(copy_row),
                                        fx.Int32(
                                            rank * physical_tokens
                                            + token_tile * tile_m
                                            + copy_row
                                        ),
                                        hidden,
                                        tile_m,
                                        1,
                                    )
                    else:
                        for copy_row in range_constexpr(tile_m):
                            code = fx.Int32(512)
                            if lane < hidden // 256:
                                code = fx.Int32(
                                    fx.generic_load(
                                        fx.Pointer(meta_storage.ptr)
                                        + copy_row * 32
                                        + lane
                                    )
                                )
                            mask = fx.Int32(
                                fx.rocdl.ballot(fx.Int32.ir_type, (code & 256) != 0)
                            )
                            count = fx.Int32(fx.ctpop(mask))
                            for _, state in range(
                                fx.Int32(0), count, fx.Int32(1), init=[mask]
                            ):
                                block = comm.wave_uniform_i32(
                                    fx.Int32(fx.cttz(state[0]))
                                )
                                # Prefix and raw tails are disjoint. No output is
                                # overwritten, and private LDS survives final wait.
                                row = fx.Int32(
                                    rank * physical_tokens + token_tile * tile_m + copy_row
                                )
                                tail = (
                                    dst_base
                                    + fx.Int64(row) * (hidden * 2)
                                    + hidden * 3 // 2
                                    + fx.Int64(block) * 128
                                )
                                offset = fx.Int32(
                                    tile_m * hidden * 3 // 4
                                    + copy_row * hidden // 4
                                    + block * 64
                                )
                                store_contiguous_run(
                                    fx.Pointer(data_storage.ptr),
                                    tail,
                                    offset,
                                    fx.Int32(0),
                                    64,
                                    1,
                                    31,
                                )
                                _reduced_mask = yield [
                                    state[0] & (state[0] - fx.Int32(1))
                                ]
        if wave == 0:
            # Shader Guide 4.10.1: only this wave issued TDM, so its explicit
            # SYS retirement covers all WG output. The prior producer barrier
            # already carries all other waves' LDS writes to this issuer.
            fx.rocdl.s_wait_tensorcnt(0)
            if const_expr(runtime_extent or reset_completion or small_tokens):
                retire_scatter_exact(arena, counters, rank, world, flag_offset, grid)
            else:
                retire_scatter_grid_parallel(
                    arena, counters, rank, world, flag_offset, workers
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
               n2, n3, world * (((runtime_width(n0, n1, n2, n3) + tile_m - 1) // tile_m + cohort_size - 1) // cohort_size * cohort_size)).launch(
            grid=(world * (((runtime_width(n0, n1, n2, n3) + tile_m - 1) // tile_m + cohort_size - 1) // cohort_size * cohort_size),), block=(threads,), stream=stream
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
