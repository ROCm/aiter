# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Gluon expert-parallel sort for gfx1250: ``ep_sort_routing`` in one launch.

The sort needs the histogram of all gates before it can place a gate. Each CTA
counts the full histogram itself with LDS atomics, so no CTA waits for another
CTA. There is no spin-wait and no state between calls. Then each CTA does a
stable scatter of its own slice of gates.
"""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr


@gluon.jit
def _add(a, b):
    return a + b


@gluon.jit
def _local_expert(
    global_id,
    emap_lds,
    gate,
    in_range,
    num_local_tokens,
    e_map_numel,
    N_EXPTS: gl.constexpr,
    TOPK: gl.constexpr,
    HAS_ROWMASK: gl.constexpr,
):
    """Local expert of each gate (N_EXPTS for a dead gate) and the live mask."""
    # Same clamp as _ep_gate_prep_scan_kernel, so both backends give the same gates.
    global_id = gl.minimum(gl.maximum(global_id, 0), e_map_numel - 1)
    local_id = emap_lds.gather(global_id, 0)
    live = in_range & (local_id >= 0) & (local_id < N_EXPTS)
    if HAS_ROWMASK:
        live = live & ((gate // TOPK) < num_local_tokens)
    return gl.where(live, local_id, N_EXPTS), live


@gluon.jit
def _count_live(
    DispatchIds,
    emap_lds,
    count_lds,
    start,
    end,
    num_local_tokens,
    e_map_numel,
    N_EXPTS: gl.constexpr,
    COUNT_BINS: gl.constexpr,
    TOPK: gl.constexpr,
    BLOCK_COUNT: gl.constexpr,
    HAS_ROWMASK: gl.constexpr,
    COUNT_LAYOUT: gl.constexpr,
):
    """Add the live gates in [start, end) to the LDS histogram ``count_lds``.

    The kernel reads only the final counts, so the order of the atomics does not
    change the result. The ids of the next chunk load before the current chunk
    is counted.
    """
    ones = gl.full([BLOCK_COUNT], 1, gl.int32, COUNT_LAYOUT)
    offs = gl.arange(0, BLOCK_COUNT, layout=COUNT_LAYOUT)
    global_id_next = gl.load(
        DispatchIds + start + offs, mask=start + offs < end, other=0
    )
    for chunk_start in range(start, end, BLOCK_COUNT):
        gate = chunk_start + offs
        global_id = global_id_next
        gate_next = gate + BLOCK_COUNT
        global_id_next = gl.load(DispatchIds + gate_next, mask=gate_next < end, other=0)
        expert, live = _local_expert(
            global_id, emap_lds, gate, gate < end, num_local_tokens, e_map_numel,
            N_EXPTS, TOPK, HAS_ROWMASK,
        )  # fmt: skip
        # A dead gate has expert == N_EXPTS. That is out of range when
        # N_EXPTS == COUNT_BINS.
        count_lds.atomic_scatter_add(
            ones, gl.minimum(expert, COUNT_BINS - 1), 0, mask=live
        )


_ep_sort_routing_repr = make_kernel_repr(
    "_ep_sort_routing_gluon_kernel",
    [
        "N_EXPTS",
        "COUNT_BINS",
        "TOPK",
        "SLICE_SIZE",
        "BLOCK_COUNT",
        "BLOCK_RANK",
        "BLOCK_TILE",
        "HAS_ROWMASK",
        "HAS_DST_ROW",
    ],
)


@gluon.jit(repr=_ep_sort_routing_repr)
def _ep_sort_routing_gluon_kernel(
    DispatchIds,  # (G,) int, global expert ids, read flat
    DispatchWeights,  # (G,) float, read flat
    ExpertMap,  # (e_map_numel,) int32, global id -> local id or -1
    NumLocalTokens,  # (1,) int32, or None to skip the row mask
    GateValid,  # (G,) int32 out
    Hist,  # (HIST_BINS,) int32 out
    GatherIndx,  # (G,) int32 out, [0, num_live) written
    ScatterIndx,  # (G,) int32 out, 0 for a dead gate
    GateScal,  # (G,) f32 out, [0, num_live) written
    TokenStart,  # (N_EXPTS+1,) int32 out == token_offs_raw
    TileStart,  # (N_EXPTS+1,) int32 out == token_offs_pad
    MDTileInfo,  # (max_num_tiles,) int32 out == block_pid_map
    DstRow,  # (G,) int32 out, or None
    SrcTokenMap,  # (max_recv,) int32 in, or None
    n_gates,
    e_map_numel,
    max_num_tiles,
    N_EXPTS: gl.constexpr,
    COUNT_BINS: gl.constexpr,  # next_pow2(N_EXPTS): the bins that the kernel counts
    HIST_BINS: gl.constexpr,  # next_pow2(N_EXPTS + 1): the size of Hist
    BLOCK_EMAP: gl.constexpr,  # next_pow2(e_map_numel): the LDS copy of ExpertMap
    TOPK: gl.constexpr,
    SLICE_SIZE: gl.constexpr,  # the gates that one CTA scatters
    BLOCK_COUNT: gl.constexpr,
    BLOCK_RANK: gl.constexpr,
    BLOCK_TILE: gl.constexpr,
    tile_dim_log2: gl.constexpr,
    HAS_ROWMASK: gl.constexpr,
    HAS_DST_ROW: gl.constexpr,
    MAX_TOK: gl.constexpr,
    PEER_ROWS: gl.constexpr,
    num_warps: gl.constexpr,
):
    """Same outputs as the two Triton kernels of ``ep_sort_routing``.

    The order inside an expert is ascending gate index, so the result is
    deterministic. CTA ``pid`` scatters the gates
    [pid * SLICE_SIZE, (pid + 1) * SLICE_SIZE).
    """
    pid = gl.program_id(0)
    num_ctas = gl.num_programs(0)
    # gfx1250 is wave32. COUNT_LAYOUT loads 4 gates in each thread.
    COUNT_LAYOUT: gl.constexpr = gl.BlockedLayout([4], [32], [num_warps], [0])
    VECTOR_LAYOUT: gl.constexpr = gl.BlockedLayout([1], [32], [num_warps], [0])
    MATRIX_LAYOUT: gl.constexpr = gl.BlockedLayout(
        [1, 1], [4, 8], [num_warps, 1], [1, 0]
    )
    SHARED_LAYOUT: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[0])

    slice_start = pid * SLICE_SIZE
    slice_end = gl.minimum(slice_start + SLICE_SIZE, n_gates)

    # Issue the independent global loads first, so that their latencies overlap.
    emap_offs = gl.arange(0, BLOCK_EMAP, layout=VECTOR_LAYOUT)
    emap = gl.load(ExpertMap + emap_offs, mask=emap_offs < e_map_numel, other=-1)
    rank_offs = gl.arange(0, BLOCK_RANK, layout=VECTOR_LAYOUT)
    global_id_next = gl.load(
        DispatchIds + slice_start + rank_offs,
        mask=slice_start + rank_offs < slice_end,
        other=0,
    )
    weight_next = gl.load(
        DispatchWeights + slice_start + rank_offs,
        mask=slice_start + rank_offs < slice_end,
        other=0.0,
    )
    if HAS_ROWMASK:
        num_local_tokens = gl.load(NumLocalTokens)
    else:
        num_local_tokens = 0

    # The expert map goes to LDS once. Each lookup is then an LDS gather.
    emap_lds = gl.allocate_shared_memory(gl.int32, [BLOCK_EMAP], SHARED_LAYOUT)
    emap_lds.store(emap)
    count_lds = gl.allocate_shared_memory(gl.int32, [COUNT_BINS], SHARED_LAYOUT)
    bins = gl.arange(0, COUNT_BINS, layout=VECTOR_LAYOUT)
    count_lds.store(gl.zeros([COUNT_BINS], gl.int32, VECTOR_LAYOUT))
    gl.barrier()

    # Pass 1: the histogram of all gates, split at the start of this slice.
    _count_live(
        DispatchIds, emap_lds, count_lds, 0, slice_start, num_local_tokens,
        e_map_numel, N_EXPTS, COUNT_BINS, TOPK, BLOCK_COUNT, HAS_ROWMASK,
        COUNT_LAYOUT,
    )  # fmt: skip
    gl.barrier()
    count_before = count_lds.load(VECTOR_LAYOUT)
    # All warps must read count_before before a warp adds the rest of the gates.
    gl.barrier()
    _count_live(
        DispatchIds, emap_lds, count_lds, slice_start, n_gates, num_local_tokens,
        e_map_numel, N_EXPTS, COUNT_BINS, TOPK, BLOCK_COUNT, HAS_ROWMASK,
        COUNT_LAYOUT,
    )  # fmt: skip
    gl.barrier()
    count = count_lds.load(VECTOR_LAYOUT)

    # The kernel does not count the sentinel bin N_EXPTS, because it is always 0.
    token_start = gl.associative_scan(count, 0, _add) - count
    num_live = gl.sum(count, 0)
    tile_count = gl.where(
        bins < N_EXPTS, (count + ((1 << tile_dim_log2) - 1)) >> tile_dim_log2, 0
    )
    tile_end = gl.associative_scan(tile_count, 0, _add)
    num_tiles = gl.sum(tile_count, 0)

    if pid == 0:
        gl.store(Hist + bins, count)
        if HIST_BINS > COUNT_BINS:
            gl.store(
                Hist + COUNT_BINS + bins,
                gl.zeros([COUNT_BINS], gl.int32, VECTOR_LAYOUT),
                mask=bins < HIST_BINS - COUNT_BINS,
            )
        gl.store(TokenStart + bins, token_start, mask=bins < N_EXPTS)
        gl.store(TileStart + bins, tile_end - tile_count, mask=bins < N_EXPTS)
        gl.store(TokenStart + N_EXPTS, num_live)
        gl.store(TileStart + N_EXPTS, num_tiles)

    # block_pid_map: each CTA writes its share of the tile slots. The experts
    # that end at or before a tile are the experts before the expert of the tile.
    tile_end_cols = gl.convert_layout(tile_end, gl.SliceLayout(0, MATRIX_LAYOUT))
    tile_count_cols = gl.convert_layout(tile_count, gl.SliceLayout(0, MATRIX_LAYOUT))
    tiles_per_cta = (max_num_tiles + num_ctas - 1) // num_ctas
    cta_tile_start = pid * tiles_per_cta
    cta_tile_end = gl.minimum(cta_tile_start + tiles_per_cta, max_num_tiles)
    for tile_chunk_start in range(cta_tile_start, cta_tile_end, BLOCK_TILE):
        tile = tile_chunk_start + gl.arange(
            0, BLOCK_TILE, layout=gl.SliceLayout(1, MATRIX_LAYOUT)
        )
        expert_before = tile_end_cols[None, :] <= tile[:, None]
        tile_expert = gl.sum(expert_before.to(gl.int32), axis=1)
        expert_first_tile = gl.sum(
            gl.where(expert_before, tile_count_cols[None, :], 0), axis=1
        )
        entry = gl.where(
            tile < num_tiles, ((tile - expert_first_tile) << 16) + tile_expert, -1
        )
        gl.store(MDTileInfo + tile, entry, mask=tile < cta_tile_end)

    # Pass 2: stable scatter of [slice_start, slice_end). The rank of a gate is
    # the number of earlier gates of the same expert in its chunk.
    next_row = token_start + count_before
    pos_i = gl.arange(0, BLOCK_RANK, layout=gl.SliceLayout(1, MATRIX_LAYOUT))
    pos_j = gl.arange(0, BLOCK_RANK, layout=gl.SliceLayout(0, MATRIX_LAYOUT))
    earlier = pos_j[None, :] < pos_i[:, None]
    for chunk_start in range(slice_start, slice_end, BLOCK_RANK):
        gate = chunk_start + rank_offs
        in_slice = gate < slice_end
        global_id = global_id_next
        weight = weight_next
        gate_next = gate + BLOCK_RANK
        global_id_next = gl.load(
            DispatchIds + gate_next, mask=gate_next < slice_end, other=0
        )
        weight_next = gl.load(
            DispatchWeights + gate_next, mask=gate_next < slice_end, other=0.0
        )
        expert, live = _local_expert(
            global_id, emap_lds, gate, in_slice, num_local_tokens, e_map_numel,
            N_EXPTS, TOPK, HAS_ROWMASK,
        )  # fmt: skip
        gl.store(GateValid + gate, live.to(gl.int32), mask=in_slice)
        # The compare uses expert: a dead gate (expert == N_EXPTS) never matches
        # a live gate.
        expert_i = gl.convert_layout(expert, gl.SliceLayout(1, MATRIX_LAYOUT))
        expert_j = gl.convert_layout(expert, gl.SliceLayout(0, MATRIX_LAYOUT))
        earlier_same = (expert_i[:, None] == expert_j[None, :]) & earlier
        rank = gl.convert_layout(
            gl.sum(earlier_same.to(gl.int32), axis=1), VECTOR_LAYOUT
        )
        # Clamp expert for the gather and the histogram: expert == COUNT_BINS is
        # out of range.
        expert_bin = gl.minimum(expert, COUNT_BINS - 1)
        sorted_row = gl.gather(next_row, expert_bin, 0) + rank
        gl.store(GatherIndx + sorted_row, gate, mask=live)
        gl.store(ScatterIndx + gate, gl.where(live, sorted_row, 0), mask=in_slice)
        gl.store(GateScal + sorted_row, weight.to(gl.float32), mask=live)
        if HAS_DST_ROW:
            # Same map and names as _ep_scatter_atomic_expt_data_kernel, keyed by
            # the sorted row.
            recv_slot = gate // TOPK
            k = gate - recv_slot * TOPK
            enc = gl.load(SrcTokenMap + recv_slot, mask=live, other=0)
            origin_pe = enc // MAX_TOK
            origin_lid = enc - origin_pe * MAX_TOK
            dst = origin_pe * PEER_ROWS + origin_lid * TOPK + k
            gl.store(DstRow + sorted_row, dst, mask=live)
        next_row += gl.histogram(
            expert_bin, COUNT_BINS, mask=live, layout=VECTOR_LAYOUT
        )

    if HAS_DST_ROW:
        # No live gate lands on the sorted rows [num_live, G): mark them "do not
        # deliver". These rows do not overlap the live rows, so there is no race.
        for chunk_start in range(
            gl.maximum(slice_start, num_live), slice_end, BLOCK_RANK
        ):
            empty_row = chunk_start + rank_offs
            gl.store(
                DstRow + empty_row,
                gl.full([BLOCK_RANK], -1, gl.int32, VECTOR_LAYOUT),
                mask=empty_row < slice_end,
            )
