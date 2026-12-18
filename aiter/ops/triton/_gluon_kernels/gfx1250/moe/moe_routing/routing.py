# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from aiter.ops.triton._gluon_kernels.common.utils import max_combine, sum_combine
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_combined_routing_atomic_repr = make_kernel_repr(
    "_combined_routing_atomic",
    [
        "tile_dim_log2",
        "GATE_BLOCK",
        "EXPT_BLOCK",
        "TILE_BLOCK",
        "num_warps",
    ],
)


@gluon.jit(repr=_combined_routing_atomic_repr)
def _combined_routing_atomic(
    ExptIndx,
    ExptScal,
    GatherIndx,
    ScatterIndx,
    GateScal,
    ExpertHist,
    TokenStart,
    TileStart,
    MDTileInfo,
    n_gates,
    n_expts_tot,
    max_num_tiles,
    tile_dim_log2: gl.constexpr,
    GATE_BLOCK: gl.constexpr,
    EXPT_BLOCK: gl.constexpr,
    TILE_BLOCK: gl.constexpr,
    num_warps: gl.constexpr,
):
    """
    Sorts the gates by expert in one workgroup and writes the outputs of
    sort_tokens. Each gate takes the next free sorted position of its expert
    with an LDS atomic, so the order within an expert is not ascending by gate
    index.
    """
    WARP_SIZE: gl.constexpr = 32
    NUM_THREADS: gl.constexpr = WARP_SIZE * num_warps
    # Each thread holds consecutive gates, so the global loads and stores are wide.
    gate_layout: gl.constexpr = gl.BlockedLayout(
        [GATE_BLOCK // NUM_THREADS], [WARP_SIZE], [num_warps], [0]
    )
    expt_layout: gl.constexpr = gl.BlockedLayout(
        [EXPT_BLOCK // NUM_THREADS], [WARP_SIZE], [num_warps], [0]
    )
    tile_layout: gl.constexpr = gl.BlockedLayout(
        [TILE_BLOCK // NUM_THREADS], [WARP_SIZE], [num_warps], [0]
    )
    smem_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[0])

    offs = gl.arange(0, GATE_BLOCK, layout=gate_layout)
    mask = offs < n_gates
    expt = gl.load(ExptIndx + offs, mask=mask, other=0).to(gl.int32)
    gate_scal = gl.load(ExptScal + offs, mask=mask)

    # 1. Count the gates of each expert. The old count is the exclusive run
    # length of the gate in its expert.
    smem_hist = gl.allocate_shared_memory(
        gl.int32,
        [EXPT_BLOCK],
        smem_layout,
        gl.zeros([EXPT_BLOCK], gl.int32, layout=expt_layout),
    )
    smem_marker = gl.allocate_shared_memory(
        gl.int32,
        [TILE_BLOCK],
        smem_layout,
        gl.zeros([TILE_BLOCK], gl.int32, layout=tile_layout),
    )
    gl.barrier()
    ones = gl.full([GATE_BLOCK], 1, gl.int32, layout=gate_layout)
    exclusive_run_lengths = smem_hist.atomic_scatter_add(ones, expt, 0, mask=mask)
    gl.barrier()

    # 2. The token start and the tile start of each expert, from one scan of
    # (hist_tile << 32) | hist_token. Entry n_expts_tot gets n_gates and the
    # tile count. smem_hist then holds the token starts.
    expts = gl.arange(0, EXPT_BLOCK, layout=expt_layout)
    hist_token = smem_hist.load(expt_layout)
    hist_tile = gl.cdiv(hist_token, 1 << tile_dim_log2)
    packed = (hist_tile.to(gl.int64) << 32) | hist_token.to(gl.int64)
    starts = gl.associative_scan(packed, 0, sum_combine) - packed
    token_starts = starts.to(gl.int32)
    tile_starts = (starts >> 32).to(gl.int32)
    gl.barrier()
    smem_hist.store(token_starts)
    smem_tile_starts = gl.allocate_shared_memory(
        gl.int32, [EXPT_BLOCK], smem_layout, tile_starts
    )

    # 3. Mark the first tile of each expert with the expert, and the first
    # unused tile with n_expts_tot. No two marks are on the same tile.
    smem_marker.atomic_scatter_max(
        expts,
        gl.minimum(tile_starts, TILE_BLOCK - 1),
        0,
        mask=((hist_tile > 0) | (expts == n_expts_tot)) & (tile_starts < TILE_BLOCK),
    )
    gl.barrier()

    # 4. The sorted position of each gate. Put the gate indices and gate_scal in
    # sorted order in LDS, so that their global stores are contiguous. A masked
    # gate keeps its own index.
    pos = gl.where(mask, smem_hist.gather(expt, 0) + exclusive_run_lengths, offs)
    smem_gather_indx = gl.allocate_shared_memory(gl.int32, [GATE_BLOCK], smem_layout)
    smem_gate_scal = gl.allocate_shared_memory(
        GateScal.dtype.element_ty, [GATE_BLOCK], smem_layout
    )
    smem_gather_indx.scatter(offs, pos, 0)
    smem_gate_scal.scatter(gate_scal, pos, 0)
    gl.barrier()

    # 5. The global stores come after the last barrier, because a barrier
    # waits for them.
    gl.store(ScatterIndx + offs, pos.to(ScatterIndx.dtype.element_ty), mask=mask)
    gl.store(
        GatherIndx + offs,
        smem_gather_indx.load(gate_layout).to(GatherIndx.dtype.element_ty),
        mask=mask,
    )
    gl.store(GateScal + offs, smem_gate_scal.load(gate_layout), mask=mask)
    gl.store(ExpertHist + expts, hist_token, mask=expts < n_expts_tot)
    gl.store(TokenStart + expts, token_starts, mask=expts <= n_expts_tot)
    gl.store(TileStart + expts, tile_starts, mask=expts <= n_expts_tot)

    # 6. The expert of a tile is the last mark at or before the tile.
    tile_offs = gl.arange(0, TILE_BLOCK, layout=tile_layout)
    expt_id = gl.associative_scan(smem_marker.load(tile_layout), 0, max_combine)
    is_used = expt_id < n_expts_tot
    expt_id = gl.where(is_used, expt_id, 0)
    block_offs = tile_offs - smem_tile_starts.gather(expt_id, 0)
    gl.store(
        MDTileInfo + tile_offs,
        gl.where(is_used, (block_offs << 16) | expt_id, -1),
        mask=tile_offs < max_num_tiles,
    )
