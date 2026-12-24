# SPDX-License-Identifier: MIT
# ruff: noqa: B023  # _write_tile is traced inside its unrolled segment.
"""Stage1 physical tile allocation, tail padding and expert-major permutation."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, ktrace, range_constexpr
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.communication_ops_utils import _device_trap

from . import communication as comm
from .stage1_plan import THREADS

# Write-through metadata (sc0 | sc1) and the first bit of the tile count tag.
WT_META = 17
PSK_SHIFT = 28


def seal_width(local_experts, split_local):
    """Use one thread per expert for split maps, up to eight otherwise."""
    return 1 if split_local else max(1, min(8, THREADS // max(1, local_experts)))


@flyc.jit
def allocated_tiles(count, BM, G, static_g0):
    """Return an expert's allocated tile count, rounded up to a multiple of G."""
    n = (count + fx.Int32(BM - 1)) // fx.Int32(BM)
    if const_expr(G > 1):
        n = ((n + fx.Int32(G - 1)) // fx.Int32(G)) * fx.Int32(G)
    if const_expr(static_g0):
        n = (n < fx.Int32(G)).select(fx.Int32(G), n)
    return n


@flyc.jit
def claim_tile_group(
    dest,
    map_index,
    local_expert,
    map_ready,
    _peer_addr,
    generation,
    error_addr,
    G,
    max_route_tiles,
):
    """Claim G adjacent physical tiles, publish G map slots, and return the base.

    tile_alloc always increments by G, so bases are G-aligned. GMM1 can therefore
    treat [base,base+G) as one BM*G-row m_block. Later logical tiles in the group
    wait for map_ready before consuming the published mapping.
    """
    base = fx.Int32(comm.atomic_add_system(_peer_addr(dest, "tile_alloc"), fx.Int32(G)))
    if base >= fx.Int32(max_route_tiles - G + 1):
        comm.atomic_add_system(error_addr, fx.Int32(1))
        # llvm.intr_trap's noreturn CFG changes normal-path VGPR/scratch
        # allocation on gfx950. The shared s_trap 2 helper preserves
        # those resources while aborting before any map or payload store.
        _device_trap()
    map_res = buffer_ops.create_buffer_resource_from_addr(
        _peer_addr(dest, "expert_tile_map")
    )
    expert_res = buffer_ops.create_buffer_resource_from_addr(
        _peer_addr(dest, "tile_expert")
    )
    for j in range_constexpr(G):
        phys = base + fx.Int32(j)
        buffer_ops.buffer_store(
            phys, map_res, map_index + fx.Int32(j), cache_modifier=WT_META
        )
        buffer_ops.buffer_store(local_expert, expert_res, phys, cache_modifier=WT_META)
    if const_expr(G > 1):
        # local_expert is relative to the local/remote segment; GMM1 uses it for weights.
        buffer_ops.buffer_store(
            local_expert,
            buffer_ops.create_buffer_resource_from_addr(
                _peer_addr(dest, "tile_expert_group")
            ),
            base // fx.Int32(G),
            cache_modifier=WT_META,
        )
    # These stores are write-through; completion makes them peer-visible without an L2 writeback.
    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
    for j in range_constexpr(G):
        # claim_relaxed: one fence already publishes map/tile_expert; G release stores
        # would each trigger a full L2 writeback.
        comm.store_i64_global_system_relaxed(map_ready + fx.Int64(j * 8), generation)
    return base


@flyc.jit
def pad_expert_tails(
    layout,
    tx,
    local_addr,
    generation,
    _spin,
    split_local,
    PAD_SKIP,
    PSK_BM32,
    INVALID_SOURCE,
):
    """Pad remote tails first in split mode. Unsplit maps are already published."""
    LOCAL_EXPERTS = layout.local_experts
    BM = layout.block_m
    G = layout.gemm1_tile_m // BM
    max_tiles_per_expert = layout.max_tiles_per_expert
    SPL = seal_width(LOCAL_EXPERTS, split_local)

    def _pad(EO):
        expert_count = buffer_ops.create_buffer_resource_from_addr(
            local_addr("expert_count")
        )
        if tx < fx.Int32(LOCAL_EXPERTS * SPL):
            if const_expr(split_local):
                pe = tx
            else:
                pe = tx // fx.Int32(SPL)
                pl = tx - pe * fx.Int32(SPL)
            count = buffer_ops.buffer_load(
                expert_count, pe + fx.Int32(EO), vec_width=1, dtype=T.i32
            )
            alloc_tiles = allocated_tiles(count, BM, G, not split_local)
            first_pad_tile = count // fx.Int32(BM)
            pad_end = alloc_tiles
            if const_expr(PSK_BM32):
                # PAD_SKIP readers: a group with one real tile
                # runs BM32 on it (GEMM1 tag G-1, GEMM2 nv 1) and skips the
                # rest; a zero-row expert's static group is skipped whole.
                pd_real = (count + fx.Int32(BM - 1)) // fx.Int32(BM)
                pd_one = (pd_real - fx.Int32(1)) % fx.Int32(G) == fx.Int32(0)
                pad_end = (count == fx.Int32(0)).select(
                    fx.Int32(0), pd_one.select(pd_real, alloc_tiles)
                )
            elif const_expr(PAD_SKIP):
                # A zero-row expert's static group is skipped whole.
                pad_end = (count == fx.Int32(0)).select(fx.Int32(0), alloc_tiles)
            tile_map_res = buffer_ops.create_buffer_resource_from_addr(
                local_addr("expert_tile_map")
            )
            sources = buffer_ops.create_buffer_resource_from_addr(
                local_addr("tile_row_source")
            )
            inputs = buffer_ops.create_buffer_resource_from_addr(
                local_addr("tile_row_input")
            )
            weights = buffer_ops.create_buffer_resource_from_addr(
                local_addr("tile_row_weight")
            )
            if const_expr(not split_local):
                map_row0 = (pe + fx.Int32(EO)) * fx.Int32(max_tiles_per_expert)
            for pad_tile in range(first_pad_tile, pad_end, fx.Int32(1)):
                if const_expr(split_local):
                    map_index = (pe + fx.Int32(EO)) * fx.Int32(
                        max_tiles_per_expert
                    ) + pad_tile
                    ktrace.range_push("wait:s1 seal map ready", map_index)
                    _spin(
                        local_addr("expert_tile_map_ready")
                        + fx.Int64(map_index) * fx.Int64(8),
                        generation,
                    )
                    ktrace.range_pop()
                else:
                    map_index = map_row0 + pad_tile
                physical = buffer_ops.buffer_load(
                    tile_map_res, map_index, vec_width=1, dtype=T.i32
                )
                # Empty tiles have no row zero. Reuse the expert's first tile.
                if const_expr(split_local):
                    first_map = (pe + fx.Int32(EO)) * fx.Int32(max_tiles_per_expert)
                else:
                    first_map = map_row0
                head_physical = buffer_ops.buffer_load(
                    tile_map_res, first_map, vec_width=1, dtype=T.i32
                )
                fallback_input = buffer_ops.buffer_load(
                    inputs, head_physical * fx.Int32(BM), vec_width=1, dtype=T.i32
                )
                # static_g0: a zero-row expert has no first row. Point padding at source row 0;
                # its source is invalid, so the computed result is never consumed.
                if const_expr(not split_local):
                    fallback_input = (count > fx.Int32(0)).select(
                        fallback_input, fx.Int32(0)
                    )
                row_start = (pad_tile == first_pad_tile).select(
                    count % fx.Int32(BM), fx.Int32(0)
                )
                if const_expr(not split_local):
                    row_start = row_start + pl
                for row in range(row_start, fx.Int32(BM), fx.Int32(SPL)):
                    dst = physical * fx.Int32(BM) + row
                    buffer_ops.buffer_store(fallback_input, inputs, dst)
                    buffer_ops.buffer_store(fx.Int32(INVALID_SOURCE), sources, dst)
                    buffer_ops.buffer_store(fx.Float32(0.0), weights, dst)

    if const_expr(split_local):
        _pad(LOCAL_EXPERTS)
    _pad(0)


@flyc.jit
def build_expert_permutation(
    layout,
    tx,
    local_addr,
    generation,
    _spin,
    error_addr,
    check_tiles,
    split_local,
    L1S,
    PSK_TAG,
    quarter,
    hot_w2,
):
    """Write the Stage2 tile map in expert order, local then remote per expert."""
    LOCAL_EXPERTS = layout.local_experts
    BM = layout.block_m
    G = layout.gemm1_tile_m // BM
    max_tiles_per_expert = layout.max_tiles_per_expert
    segs = (0, LOCAL_EXPERTS) if split_local else (0,)
    PS = seal_width(LOCAL_EXPERTS, split_local)
    pe = tx // fx.Int32(PS)
    pl = tx - pe * fx.Int32(PS)
    counts_res = buffer_ops.create_buffer_resource_from_addr(local_addr("expert_count"))
    sorted_e_res = buffer_ops.create_buffer_resource_from_addr(
        local_addr("tile_expert_sorted")
    )
    inv_res = buffer_ops.create_buffer_resource_from_addr(local_addr("tile_src_of_dst"))
    if tx < fx.Int32(LOCAL_EXPERTS * PS):
        my_base = fx.Int32(0)
        all_tiles = fx.Int32(0)
        # range_constexpr, not a runtime loop: the accumulator is
        # loop-carried and this package only ever carries values
        # across unrolled loops.  One cache line of counts per segment.
        for si in range_constexpr(len(segs)):
            so = segs[si]
            for e in range_constexpr(LOCAL_EXPERTS):
                c = buffer_ops.buffer_load(
                    counts_res, fx.Int32(so + e), vec_width=1, dtype=T.i32
                )
                n = allocated_tiles(c, BM, G, not split_local)
                my_base = my_base + (fx.Int32(e) < pe).select(n, fx.Int32(0))
                all_tiles = all_tiles + n
        if (tx == fx.Int32(0)) & (all_tiles != check_tiles):
            comm.atomic_add_system(error_addr, fx.Int32(1))
        tile_map = buffer_ops.create_buffer_resource_from_addr(
            local_addr("expert_tile_map")
        )
        # The two group maps have regions only when G>1. Even resource construction
        # raises KeyError during tracing at G=1; all uses stay inside const_expr(G > 1).
        group_e_res = (
            buffer_ops.create_buffer_resource_from_addr(local_addr("tile_expert_group"))
            if G > 1
            else None
        )
        run_base = my_base
        for si in range_constexpr(len(segs)):
            so = segs[si]
            map0 = (pe + fx.Int32(so)) * fx.Int32(max_tiles_per_expert)
            my_count = buffer_ops.buffer_load(
                counts_res, pe + fx.Int32(so), vec_width=1, dtype=T.i32
            )
            my_tiles = allocated_tiles(my_count, BM, G, not split_local)
            if const_expr(PSK_TAG):
                my_real = (my_count + fx.Int32(BM - 1)) // fx.Int32(BM)

            def _write_tile(j):
                src = buffer_ops.buffer_load(
                    tile_map, map0 + j, vec_width=1, dtype=T.i32
                )
                dst = run_base + j
                buffer_ops.buffer_store(pe, sorted_e_res, dst)
                if const_expr(quarter):
                    short = my_count - j * fx.Int32(BM) <= fx.Int32(16)
                    src = src | short.select(fx.Int32(1 << PSK_SHIFT), fx.Int32(0))
                if const_expr(PSK_TAG):
                    # Real 32-row tiles from j on, capped at G (see PSK_TAG).
                    rem = my_real - j
                    rem = (rem < fx.Int32(0)).select(fx.Int32(0), rem)
                    rem = (rem > fx.Int32(G)).select(fx.Int32(G), rem)
                    if const_expr(hot_w2):
                        # Bit 30 on a group head (single kernel, stage2
                        # hot_w2): the expert's rows, from this launch's
                        # counts, span further m-blocks reading the same
                        # W2 slice. Bits 28-29 keep the real-tile count;
                        # stage2 decodes the two fields separately.
                        reuse = (
                            (my_count > fx.Int32((G + 1) * BM))
                            & (rem >= fx.Int32(2))
                            & (j % fx.Int32(G) == fx.Int32(0))
                        )
                        rem = rem | reuse.select(fx.Int32(4), fx.Int32(0))
                    src = src | (rem << fx.Int32(PSK_SHIFT))
                buffer_ops.buffer_store(src, inv_res, dst)

            if const_expr(split_local and G == 3 and not L1S):
                for first in range(fx.Int32(0), my_tiles, fx.Int32(G)):
                    head = local_addr("expert_tile_map_ready") + fx.Int64(
                        map0 + first
                    ) * fx.Int64(8)
                    samples = [
                        fx.Int64(
                            comm.load_i64_global_system_relaxed(
                                head + fx.Int64(slot * 8)
                            )
                        )
                        for slot in range_constexpr(G)
                    ]
                    for slot in range_constexpr(G):
                        seen = samples[slot]
                        while seen < generation:
                            seen = fx.Int64(
                                comm.load_i64_global_system_relaxed(
                                    head + fx.Int64(slot * 8)
                                )
                            )
                    comm.fence_system_acquire()
                    for slot in range_constexpr(G):
                        _write_tile(first + fx.Int32(slot))
            else:
                for j in range(pl, my_tiles, fx.Int32(PS)):
                    map_index = map0 + j
                    if const_expr(split_local):
                        ktrace.range_push("wait:s1 perm map ready", map_index)
                        _spin(
                            local_addr("expert_tile_map_ready")
                            + fx.Int64(map_index) * fx.Int64(8),
                            generation,
                        )
                        ktrace.range_pop()
                    _write_tile(j)
            if const_expr(G > 1):
                # GMM1 uses groups as m_blocks, so provide group-level expert IDs and destinations.
                # run_base is a G-aligned prefix sum, and source bases come from whole-group
                # claims, aligning both sides to G. Use a separate group loop without modulo
                # on the induction variable or conditional stores in its body.
                for jg in range(pl, my_tiles // fx.Int32(G), fx.Int32(PS)):
                    j0 = jg * fx.Int32(G)
                    head_src = buffer_ops.buffer_load(
                        tile_map,
                        map0 + j0,
                        vec_width=1,
                        dtype=T.i32,
                    )
                    head_group = head_src // fx.Int32(G)
                    buffer_ops.buffer_store(pe, group_e_res, head_group)
            run_base = run_base + my_tiles
