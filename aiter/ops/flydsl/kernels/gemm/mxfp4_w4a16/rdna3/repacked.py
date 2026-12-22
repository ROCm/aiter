# SPDX-License-Identifier: MIT

"""General WMMA with direct B interleaving, local split-K or last-arrival reduction."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, scf
from flydsl.expr.typing import Vector

from .common import (
    MX_BLOCK_K,
    RUNTIME_M,
    _bf16_tables,
    _copy_tail_segments,
    _copy_valid_columns,
    _create_staging_views,
    _create_staging_views_linear,
    _decode_bf16_word,
    _decode_edge_word,
    _decode_mxfp4_word,
    _lds_slot,
    _register_bf16_tables,
    _row_extent,
    _runtime_m_output_tile,
    _slot_view,
    _tail_segments,
    _word_coordinates,
)
from .compact_partials import reduce_tiny_m_partials


def _checked_bf16_tables(scale, select_bias):
    # Merge just four table words across the branch. The lane can then
    # unpack every word for this channel with the same byte permutations.
    normal = (scale >= 2) & (scale <= 252)
    lookup = scf.IfOp(normal.ir_value(), [fx.Uint32.ir_type] * 4, has_else=True)
    with ir.InsertionPoint(lookup.then_block):
        scf.yield_([v.ir_value() for v in _bf16_tables(scale, select_bias)])
    with ir.InsertionPoint(lookup.else_block):
        scf.yield_([v.ir_value() for v in _register_bf16_tables(scale)])
    return tuple(fx.Uint32(v) for v in lookup.results)


@flyc.kernel
def _matmul_mxfp4_repacked(
    a: fx.Tensor,
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    c: fx.Tensor,
    partials,
    counters,
    m: fx.Constexpr,
    n: fx.Constexpr,
    k: fx.Constexpr,
    *,
    GROUP_TILE_M: fx.Constexpr,
    GROUP_TILE_N: fx.Constexpr,
    STAGE_K: fx.Constexpr,
    WAVES_M: fx.Constexpr,
    WAVES_N: fx.Constexpr,
    WAVE_GROUPS_M: fx.Constexpr,
    WAVE_GROUPS_N: fx.Constexpr,
    K_UNROLL: fx.Constexpr,
    RIGHT_CACHE_MODIFIER: fx.Constexpr,
    LEFT_CACHE_MODIFIER: fx.Constexpr,
    LEFT_IN_REGISTERS: fx.Constexpr,
    RIGHT_IN_REGISTERS: fx.Constexpr,
    GROUP_M: fx.Constexpr,
    SPLIT_K: fx.Constexpr,
    A_ROW_LAYOUT: fx.Constexpr,
    B_ROW_LAYOUT: fx.Constexpr,
    LDS_BUFFERS: fx.Constexpr,
    SERPENTINE_TRAVERSAL: fx.Constexpr = False,
    TWO_ACCUMULATOR_REDUCTION: fx.Constexpr = False,
    COLUMN_SHIFT_PER_ROW: fx.Constexpr = 0,
    SHARED_LDS_SCALE_TABLE: fx.Constexpr = False,
    COMPACT_MODE: fx.Constexpr = 0,
    FENCE_STAGE_LOADS: fx.Constexpr = False,
    HOIST_B_SCALE_GUARD: fx.Constexpr = False,
    SPLIT_K_IN_WORKGROUP: fx.Constexpr = False,
    RIGHT_CACHE_HOT_STAGES: fx.Constexpr = 0,
    RIGHT_CACHE_PHASE_LENGTH: fx.Constexpr = 4,
    B_DECODE_INTERLEAVE: fx.Constexpr = False,
    COOPERATIVE_DIRECT_B: fx.Constexpr = False,
    LAST_SPLIT_PARTIAL_BYPASS: fx.Constexpr = False,
):
    # Interleave and last-arrival bypass use a fixed cache policy per stage.
    FIXED_STAGING = B_DECODE_INTERLEAVE or LAST_SPLIT_PARTIAL_BYPASS
    MMA_M, MMA_N, MMA_K = 16, 16, 16
    WAVE_GROUPS = WAVE_GROUPS_M * WAVE_GROUPS_N
    BLOCK_M = GROUP_TILE_M * WAVE_GROUPS_M
    BLOCK_N = GROUP_TILE_N * WAVE_GROUPS_N
    THREADS_PER_GROUP = 32 * WAVES_M * WAVES_N
    THREADS_PER_TILE = THREADS_PER_GROUP * WAVE_GROUPS
    thread_in_tile = fx.thread_idx.x
    if fx.const_expr(SPLIT_K_IN_WORKGROUP):
        thread_in_tile = thread_in_tile % THREADS_PER_TILE
    wave_group = thread_in_tile // THREADS_PER_GROUP
    thread_id_in_wave_group = thread_in_tile % THREADS_PER_GROUP
    B_ROW_PADDING = B_ROW_LAYOUT[2] - STAGE_K
    B_ROWS_ARE_FACTORED = isinstance(B_ROW_LAYOUT[0], tuple)
    lds_address_spaces = ir.ArrayAttr.get(
        [ir.Attribute.parse("#gpu.address_space<workgroup>")]
    )
    barrier_scope = (
        gpu.BarrierScope.Subgroup if WAVE_GROUPS > 1 else gpu.BarrierScope.Workgroup
    )
    def lds_barrier():
        if fx.const_expr(not LEFT_IN_REGISTERS or not RIGHT_IN_REGISTERS):
            fx.barrier(address_spaces=lds_address_spaces, scope=barrier_scope)

    a_buffer = fx.rocdl.make_buffer_tensor(a, max_size=False)
    b_packed_buffer = fx.rocdl.make_buffer_tensor(b_packed, max_size=False)
    b_scales_buffer = fx.rocdl.make_buffer_tensor(b_scales, max_size=False)
    c_buffer = fx.rocdl.make_buffer_tensor(c, max_size=False)
    if fx.const_expr(FIXED_STAGING):
        if fx.const_expr(LAST_SPLIT_PARTIAL_BYPASS):
            a_global_view = fx.make_view(
                fx.get_iter(a_buffer),
                fx.make_layout((m, k), (k, 1)),
            )
            c_global_view = fx.make_view(
                fx.get_iter(c_buffer),
                fx.make_layout((m, n), (n, 1)),
            )
        else:
            rows = _row_extent(a, m)
            a_global_view = fx.make_view(
                fx.get_iter(a_buffer),
                fx.make_layout((rows, k), (k, 1)),
            )
            c_global_view = fx.make_view(
                fx.get_iter(c_buffer),
                fx.make_layout((rows, n), (n, 1)),
            )
    else:
        rows = _row_extent(a, m)
        a_global_view = fx.make_view(
            fx.get_iter(a_buffer),
            fx.make_layout((rows, k), (k, 1)),
        )
        c_global_view = fx.make_view(
            fx.get_iter(c_buffer),
            fx.make_layout((rows, n), (n, 1)),
        )
    REAL_K_STAGES = fx.ceildiv(k, STAGE_K).value
    HAS_EMPTY_K_STAGES = REAL_K_STAGES % SPLIT_K != 0
    # For full K32 stages, issue each half of the next A load after its
    # current WMMA fragment is consumed. Empty stages still need load_stage.
    STAGGER_A = (
        FENCE_STAGE_LOADS and LEFT_IN_REGISTERS and SHARED_LDS_SCALE_TABLE
        and STAGE_K == 32 and not HAS_EMPTY_K_STAGES
    )
    HAS_K_TAIL = k % STAGE_K != 0
    HAS_N_TAIL = n % BLOCK_N != 0
    if fx.const_expr(FIXED_STAGING):
        if fx.const_expr(LAST_SPLIT_PARTIAL_BYPASS):
            if fx.const_expr(HAS_K_TAIL):
                a_coordinates = fx.make_view(
                    fx.make_int_tuple((0, 0)), fx.make_identity_layout((m, k))
                )
                a_coordinate_tiles = fx.flat_divide(a_coordinates, (BLOCK_M, STAGE_K))
            if fx.const_expr(HAS_N_TAIL):
                c_coordinates = fx.make_view(
                    fx.make_int_tuple((0, 0)), fx.make_identity_layout((m, n))
                )
                c_coordinate_tiles = fx.flat_divide(c_coordinates, (BLOCK_M, BLOCK_N))
        else:
            if fx.const_expr(HAS_K_TAIL):
                a_coordinates = fx.make_view(
                    fx.make_int_tuple((0, 0)), fx.make_identity_layout((rows, k))
                )
                a_coordinate_tiles = fx.flat_divide(a_coordinates, (BLOCK_M, STAGE_K))
            if fx.const_expr(HAS_N_TAIL):
                c_coordinates = fx.make_view(
                    fx.make_int_tuple((0, 0)), fx.make_identity_layout((rows, n))
                )
                c_coordinate_tiles = fx.flat_divide(c_coordinates, (BLOCK_M, BLOCK_N))
    else:
        LEFT_TAIL_SEGMENTS = _tail_segments(k)
        PARTIAL_WORD_MASK = sum(
            15 << (8 * (slot % 4) + 4 * (slot // 4)) for slot in range(k % 8)
        )
        if fx.const_expr(HAS_K_TAIL):
            a_coordinates = fx.make_view(
                fx.make_int_tuple((0, 0)), fx.make_identity_layout((rows, k))
            )
            a_coordinate_tiles = fx.flat_divide(a_coordinates, (BLOCK_M, STAGE_K))
        if fx.const_expr(HAS_N_TAIL):
            c_coordinates = fx.make_view(
                fx.make_int_tuple((0, 0)), fx.make_identity_layout((rows, n))
            )
            c_coordinate_tiles = fx.flat_divide(c_coordinates, (BLOCK_M, BLOCK_N))
    group_layout = fx.make_layout((WAVE_GROUPS_M, WAVE_GROUPS_N), (WAVE_GROUPS_N, 1))
    group_coords = fx.idx2crd(wave_group, group_layout)
    group_row = fx.get_scalar(group_coords[0])
    group_col = fx.get_scalar(group_coords[1])
    c_block_tiles = fx.flat_divide(c_global_view, (BLOCK_M, BLOCK_N))
    if fx.const_expr(FIXED_STAGING):
        if fx.const_expr(LAST_SPLIT_PARTIAL_BYPASS):
            blocks_m = fx.size(c_block_tiles.shape[2]).to_py_value()
    blocks_n = fx.size(c_block_tiles.shape[3]).to_py_value()
    if fx.const_expr(FIXED_STAGING):
        if fx.const_expr(LAST_SPLIT_PARTIAL_BYPASS):
            group_m_width = min(GROUP_M, blocks_m)
        output_block_id = fx.block_idx.x // SPLIT_K
        split_id = fx.block_idx.x % SPLIT_K
        if fx.const_expr(LAST_SPLIT_PARTIAL_BYPASS):
            full_m_groups, tail_rows = divmod(blocks_m, group_m_width)
            full_rows = full_m_groups * group_m_width
            full_tile_count = full_rows * blocks_n
            block_row = fx.Int32(0)
            block_col = fx.Int32(0)
            if tail_rows > 0 and output_block_id >= full_tile_count:
                tail_layout = fx.make_ordered_layout((tail_rows, blocks_n), (0, 1))
                tail_coords = fx.idx2crd(output_block_id - full_tile_count, tail_layout)
                block_row = full_rows + fx.get_scalar(tail_coords[0])
                block_col = fx.Int32(fx.get_scalar(tail_coords[1]))
            else:
                full_layout = fx.make_ordered_layout(
                    (group_m_width, blocks_n, full_m_groups), (0, 1, 2)
                )
                full_coords = fx.idx2crd(output_block_id, full_layout)
                block_row = fx.get_scalar(full_coords[2]) * group_m_width + fx.get_scalar(
                    full_coords[0]
                )
                block_col = fx.Int32(fx.get_scalar(full_coords[1]))
            if fx.const_expr(SERPENTINE_TRAVERSAL and blocks_m > group_m_width):
                reverse_columns = ((block_row // group_m_width) % 2) != 0
                block_col = reverse_columns.select(fx.Int32(blocks_n - 1) - block_col, block_col)
        else:
            if fx.const_expr(m == RUNTIME_M):
                blocks_m = fx.Int32(fx.ceildiv(rows, BLOCK_M))
                block_row, block_col = _runtime_m_output_tile(
                    output_block_id, blocks_m, blocks_n, GROUP_M, SERPENTINE_TRAVERSAL,
                )
            else:
                blocks_m = fx.size(c_block_tiles.shape[2]).to_py_value()
                group_m_width = min(GROUP_M, blocks_m)
                full_m_groups, tail_rows = divmod(blocks_m, group_m_width)
                full_rows = full_m_groups * group_m_width
                full_tile_count = full_rows * blocks_n

                # Five tile rows, two columns and group width three give full tile IDs
                # 0–5 and tail tile IDs 6–9. Tail-local IDs 0–3 cover rows 3–4.
                block_row = fx.Int32(0)
                block_col = fx.Int32(0)
                if tail_rows > 0 and output_block_id >= full_tile_count:
                    tail_layout = fx.make_ordered_layout((tail_rows, blocks_n), (0, 1))
                    tail_coords = fx.idx2crd(output_block_id - full_tile_count, tail_layout)
                    block_row = full_rows + fx.get_scalar(tail_coords[0])
                    block_col = fx.Int32(fx.get_scalar(tail_coords[1]))
                else:
                    full_layout = fx.make_ordered_layout(
                        (group_m_width, blocks_n, full_m_groups), (0, 1, 2)
                    )
                    full_coords = fx.idx2crd(output_block_id, full_layout)
                    block_row = fx.get_scalar(full_coords[2]) * group_m_width + fx.get_scalar(
                        full_coords[0]
                    )
                    block_col = fx.Int32(fx.get_scalar(full_coords[1]))

                # Reverse the N sweep on alternating M groups so the row transition
                # starts at the end of B just visited by the preceding group.
                if fx.const_expr(SERPENTINE_TRAVERSAL and blocks_m > group_m_width):
                    reverse_columns = ((block_row // group_m_width) % 2) != 0
                    block_col = reverse_columns.select(fx.Int32(blocks_n - 1) - block_col, block_col)
    else:
        if fx.const_expr(SPLIT_K_IN_WORKGROUP):
            output_block_id = fx.block_idx.x
            split_id = fx.thread_idx.x // THREADS_PER_TILE
        else:
            output_block_id = fx.block_idx.x // SPLIT_K
            split_id = fx.block_idx.x % SPLIT_K
        if fx.const_expr(m == RUNTIME_M):
            blocks_m = fx.Int32(fx.ceildiv(rows, BLOCK_M))
            block_row, block_col = _runtime_m_output_tile(
                output_block_id, blocks_m, blocks_n, GROUP_M, SERPENTINE_TRAVERSAL,
            )
        else:
            blocks_m = fx.size(c_block_tiles.shape[2]).to_py_value()
            group_m_width = min(GROUP_M, blocks_m)
            full_m_groups, tail_rows = divmod(blocks_m, group_m_width)
            full_rows = full_m_groups * group_m_width
            full_tile_count = full_rows * blocks_n

            # Five tile rows, two columns and group width three give full tile IDs
            # 0–5 and tail tile IDs 6–9. Tail-local IDs 0–3 cover rows 3–4.
            block_row = fx.Int32(0)
            block_col = fx.Int32(0)
            if tail_rows > 0 and output_block_id >= full_tile_count:
                tail_layout = fx.make_ordered_layout((tail_rows, blocks_n), (0, 1))
                tail_coords = fx.idx2crd(output_block_id - full_tile_count, tail_layout)
                block_row = full_rows + fx.get_scalar(tail_coords[0])
                block_col = fx.Int32(fx.get_scalar(tail_coords[1]))
            else:
                full_layout = fx.make_ordered_layout(
                    (group_m_width, blocks_n, full_m_groups), (0, 1, 2)
                )
                full_coords = fx.idx2crd(output_block_id, full_layout)
                block_row = fx.get_scalar(full_coords[2]) * group_m_width + fx.get_scalar(full_coords[0])
                block_col = fx.Int32(fx.get_scalar(full_coords[1]))

            # Reverse the N sweep on alternating M groups to reuse the last B tile.
            if fx.const_expr(SERPENTINE_TRAVERSAL and blocks_m > group_m_width):
                reverse_columns = ((block_row // group_m_width) % 2) != 0
                block_col = reverse_columns.select(fx.Int32(blocks_n - 1) - block_col, block_col)
    if fx.const_expr(COLUMN_SHIFT_PER_ROW != 0):
        block_col = (block_col + block_row * COLUMN_SHIFT_PER_ROW) % blocks_n
    c_block_view = fx.slice(c_block_tiles, (None, None, block_row, block_col))
    c_group_tiles = fx.flat_divide(c_block_view, (GROUP_TILE_M, GROUP_TILE_N))
    c_group_view = fx.slice(c_group_tiles, (None, None, group_row, group_col))
    output_group_layout = fx.make_layout(
        (blocks_m * WAVE_GROUPS_M, blocks_n * WAVE_GROUPS_N),
        (blocks_n * WAVE_GROUPS_N, 1),
    )
    output_group_row = block_row * WAVE_GROUPS_M + group_row
    output_group_col = block_col * WAVE_GROUPS_N + group_col
    flat_group_id = fx.get_scalar(
        fx.crd2idx((output_group_row, output_group_col), output_group_layout)
    )
    a_block_tiles = fx.flat_divide(a_global_view, (BLOCK_M, STAGE_K))
    mma_atom = fx.make_mma_atom(
        fx.rocdl.WMMA(MMA_M, MMA_N, MMA_K, fx.BFloat16, fx.Float32)
    )
    mma = fx.make_tiled_mma(
        mma_atom, fx.make_layout((WAVES_M, WAVES_N, 1), (1, WAVES_M, 0))
    )
    copy_128b = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
    copy_16b = fx.make_copy_atom(fx.UniversalCopy16b(), fx.BFloat16)
    b_thread_layout = fx.make_layout((GROUP_TILE_N, 1), (1, 0))
    b_packed_load = fx.make_copy_atom(
        fx.rocdl.BufferCopy32b(RIGHT_CACHE_MODIFIER), fx.Uint8
    )
    packed_value_layout = fx.make_layout((1, 4), (1, 1))
    packed_copy_tile, packed_copy_tv = fx.make_layout_tv(
        b_thread_layout, packed_value_layout
    )
    b_packed_copy = fx.make_tiled_copy(b_packed_load, packed_copy_tv, packed_copy_tile)
    b_scale_load = fx.make_copy_atom(
        fx.rocdl.BufferCopy8b(RIGHT_CACHE_MODIFIER), fx.Uint8
    )
    scale_value_layout = fx.make_layout((1, 1), (1, 1))
    scale_copy_tile, scale_copy_tv = fx.make_layout_tv(
        b_thread_layout, scale_value_layout
    )
    b_scale_copy = fx.make_tiled_copy(b_scale_load, scale_copy_tv, scale_copy_tile)
    if fx.const_expr(not FIXED_STAGING):
        if fx.const_expr(RIGHT_CACHE_HOT_STAGES):
            b_packed_hot_load = fx.make_copy_atom(fx.rocdl.BufferCopy32b(2), fx.Uint8)
            b_scale_hot_load = fx.make_copy_atom(fx.rocdl.BufferCopy8b(2), fx.Uint8)
    a_block_model = fx.slice(a_block_tiles, (None, None, 0, 0))
    a_group_models = fx.flat_divide(a_block_model, (GROUP_TILE_M, STAGE_K))
    a_group_global_view = fx.slice(a_group_models, (None, None, 0, 0))
    if fx.const_expr(FIXED_STAGING):
        a_group_staging_view, b_group_staging_view = _create_staging_views_linear(
            a_group_global_view,
            GROUP_TILE_M,
            GROUP_TILE_N,
            STAGE_K,
            LEFT_IN_REGISTERS,
            RIGHT_IN_REGISTERS,
            WAVE_GROUPS_M,
            WAVE_GROUPS_N,
            group_row,
            group_col,
            A_ROW_LAYOUT,
            B_ROW_LAYOUT,
            LDS_BUFFERS,
        )
    else:
        shared = None
        if fx.const_expr(SPLIT_K_IN_WORKGROUP or not LEFT_IN_REGISTERS or not RIGHT_IN_REGISTERS):
            shared = fx.SharedAllocator()
        a_group_staging_view, b_group_staging_view = _create_staging_views(
            a_group_global_view,
            GROUP_TILE_M,
            GROUP_TILE_N,
            STAGE_K,
            LEFT_IN_REGISTERS,
            RIGHT_IN_REGISTERS,
            WAVE_GROUPS_M,
            WAVE_GROUPS_N,
            group_row,
            group_col,
            A_ROW_LAYOUT,
            B_ROW_LAYOUT,
            LDS_BUFFERS,
            LDS_SPLITS=SPLIT_K if SPLIT_K_IN_WORKGROUP else 1,
            split_id=split_id,
            shared=shared,
        )
    A_SLOT_STRIDE = WAVE_GROUPS * GROUP_TILE_M * A_ROW_LAYOUT[2]
    B_SLOT_STRIDE = WAVE_GROUPS * GROUP_TILE_N * B_ROW_LAYOUT[2]
    thread_mma = mma.thr_slice(thread_id_in_wave_group)
    c_accum = thread_mma.make_fragment_C(c_group_view)
    ACCUMULATOR_VALUES = fx.size(c_accum.shape).to_py_value()
    c_accum.fill(0)
    staging_value_layout = fx.make_ordered_layout((1, 8), (1, 0))
    a_gmem_load = fx.make_copy_atom(
        fx.rocdl.BufferCopy128b(LEFT_CACHE_MODIFIER), fx.BFloat16
    )
    if fx.const_expr(FIXED_STAGING):
        if fx.const_expr(LEFT_IN_REGISTERS):
            # Allocate per-thread registers for two full A stages in WMMA layout.
            # Staging holds the next load while compute holds the current stage.
            a_staging_fragment = thread_mma.make_fragment_A(a_group_global_view)
            a_compute_fragment = fx.make_fragment_like(a_staging_fragment)
            a_global_thread_copy = fx.make_tiled_copy_A(a_gmem_load, mma).get_slice(
                thread_id_in_wave_group
            )
        else:
            # Cooperatively load contiguous K chunks for the padded A tile in LDS.
            a_staging_thread_layout = fx.make_ordered_layout(
                (THREADS_PER_GROUP // (STAGE_K // 8), STAGE_K // 8),
                (1, 0),
            )
            a_staging_copy_tile, a_staging_copy_tv = fx.make_layout_tv(
                a_staging_thread_layout, staging_value_layout
            )
            a_staging_thread_copy = fx.make_tiled_copy(
                copy_128b, a_staging_copy_tv, a_staging_copy_tile
            ).get_slice(thread_id_in_wave_group)
            a_staging_destination = a_staging_thread_copy.partition_D(a_group_staging_view)
            a_staging_fragment = fx.make_fragment_like(a_staging_destination)

            a_global_thread_copy = fx.make_tiled_copy(
                a_gmem_load, a_staging_copy_tv, a_staging_copy_tile
            ).get_slice(thread_id_in_wave_group)
    else:
        if fx.const_expr(LEFT_IN_REGISTERS):
            # Allocate per-thread registers for two full A stages in WMMA layout.
            # Staging holds the next load while compute holds the current stage.
            a_staging_fragment = thread_mma.make_fragment_A(a_group_global_view)
            a_compute_fragment = fx.make_fragment_like(a_staging_fragment)
        else:
            # Cooperatively load contiguous K chunks for the padded A tile in LDS.
            a_staging_thread_layout = fx.make_ordered_layout(
                (THREADS_PER_GROUP // (STAGE_K // 8), STAGE_K // 8),
                (1, 0),
            )
            a_staging_copy_tile, a_staging_copy_tv = fx.make_layout_tv(
                a_staging_thread_layout, staging_value_layout
            )
            a_staging_thread_copy = fx.make_tiled_copy(
                copy_128b, a_staging_copy_tv, a_staging_copy_tile
            ).get_slice(thread_id_in_wave_group)
            a_staging_destination = a_staging_thread_copy.partition_D(a_group_staging_view)
            a_staging_fragment = fx.make_fragment_like(a_staging_destination)
        def make_a_global_copy(atom):
            if fx.const_expr(LEFT_IN_REGISTERS):
                return fx.make_tiled_copy_A(atom, mma).get_slice(thread_id_in_wave_group)
            return fx.make_tiled_copy(
                atom, a_staging_copy_tv, a_staging_copy_tile
            ).get_slice(thread_id_in_wave_group)
        a_global_thread_copy = make_a_global_copy(a_gmem_load)
    a_global_destination = a_global_thread_copy.retile(a_staging_fragment)
    if fx.const_expr(not RIGHT_IN_REGISTERS):
        # Distribute the (channel, eight-weight K word) pairs over the staging lanes.
        WORDS_PER_CHANNEL = STAGE_K // 8
        WORDS_PER_THREAD = GROUP_TILE_N * WORDS_PER_CHANNEL // THREADS_PER_GROUP
        if fx.const_expr(B_ROWS_ARE_FACTORED):
            b_lds_words = fx.flat_divide(b_group_staging_view, (GROUP_TILE_N, 8))
        b_packed_staging_fragment = fx.make_rmem_tensor(WORDS_PER_THREAD, fx.Uint32)
        b_scale_staging_fragment = fx.make_rmem_tensor(WORDS_PER_THREAD, fx.Uint8)
    lds_read = copy_128b if STAGE_K == 32 else copy_16b
    a_group_staging_tiled = fx.flat_divide(a_group_staging_view, (GROUP_TILE_M, MMA_K))
    a_group_staging_mma_initial_view = fx.slice(
        a_group_staging_tiled, (None, None, 0, 0)
    )
    a_r_tile = thread_mma.make_fragment_A(a_group_staging_mma_initial_view)
    if fx.const_expr(LEFT_IN_REGISTERS):
        # Divide the three fragment axes into three inner and three outer axes.
        # For example, (16, 2, 2) becomes (16, 2, 1, 1, 1, 2) for two K steps.
        a_compute_tiled = fx.flat_divide(
            a_compute_fragment, (MMA_K, GROUP_TILE_M // (MMA_M * WAVES_M), 1)
        )
        a_r_destination = a_r_tile
    else:
        a_lds2reg_thread_copy = fx.make_tiled_copy_A(lds_read, mma).get_slice(
            thread_id_in_wave_group
        )
        a_r_destination = a_lds2reg_thread_copy.retile(a_r_tile)
    if fx.const_expr(RIGHT_IN_REGISTERS):
        # A typed shape model gives the WMMA register layout of (N,K).
        b_group_model = fx.make_view(
            fx.get_iter(a_group_staging_view),
            fx.make_layout((GROUP_TILE_N, STAGE_K), (1, GROUP_TILE_N)),
        )
        b_stage_model = fx.flat_divide(b_group_model, (GROUP_TILE_N, MMA_K))
        b_r_tile = thread_mma.make_fragment_B(
            fx.slice(b_stage_model, (None, None, 0, 0))
        )
        b_r_destination = b_r_tile
        b_compute_fragment = thread_mma.make_fragment_B(b_group_model)
        B_COLUMNS_PER_THREAD = GROUP_TILE_N // (MMA_N * WAVES_N)
        # Use 16-row slots when a stage starts between two scale boundaries.
        B_REGISTER_ROWS_PER_SCALE = MX_BLOCK_K if STAGE_K % MX_BLOCK_K == 0 else MMA_K
        B_REGISTER_SCALE_SLOTS = STAGE_K // B_REGISTER_ROWS_PER_SCALE
        B_REGISTER_WORDS_PER_COLUMN = STAGE_K // 8
        B_REGISTER_WORDS_PER_SCALE = B_REGISTER_ROWS_PER_SCALE // 8
        b_packed_register_fragment = fx.make_rmem_tensor(
            B_REGISTER_WORDS_PER_COLUMN * B_COLUMNS_PER_THREAD, fx.Uint32
        )
        b_scale_register_fragment = fx.make_rmem_tensor(
            B_REGISTER_SCALE_SLOTS * B_COLUMNS_PER_THREAD, fx.Uint8
        )
        b_compute_tiled = fx.flat_divide(
            b_compute_fragment, (MMA_K, B_COLUMNS_PER_THREAD, 1)
        )
        # gfx11 WMMA duplicates each lane's B column in the other half-wave.
        wave_n = thread_id_in_wave_group // 32 // WAVES_M
        b_first_column = wave_n * MMA_N + thread_id_in_wave_group % MMA_N
    else:
        b_group_staging_tiled = fx.flat_divide(
            b_group_staging_view, (GROUP_TILE_N, MMA_K)
        )

        # One K=16 slice of B determines the operand register shape.
        b_group_staging_initial_view = fx.slice(
            b_group_staging_tiled, (None, None, 0, 0)
        )

        b_group_staging2reg_copy_plan = fx.make_tiled_copy_B(lds_read, mma)

        b_lds2reg_thread_copy = b_group_staging2reg_copy_plan.get_slice(
            thread_id_in_wave_group
        )

        b_r_tile = thread_mma.make_fragment_B(b_group_staging_initial_view)

        b_r_destination = b_lds2reg_thread_copy.retile(b_r_tile)
    def b_word_tile(buffer, local_channel, first_k, group_k, copy_bytes):
        first_channel = output_group_col * GROUP_TILE_N
        start = ((first_k // group_k) * n + first_channel) * copy_bytes
        if fx.const_expr(FIXED_STAGING):
            if fx.const_expr(HAS_N_TAIL):
                # A channel past N would otherwise read the next K group's bytes.
                start = (first_channel + local_channel < n).select(
                    start, (k // group_k) * n * copy_bytes
                )
        else:
            if fx.const_expr(HAS_N_TAIL):
                # A channel past N would otherwise read the next K group's bytes.
                start = (first_channel + local_channel < n).select(
                    start, fx.ceildiv(k, group_k).value * n * copy_bytes
                )
        return fx.make_view(
            fx.get_iter(buffer) + start,
            fx.make_layout((GROUP_TILE_N, copy_bytes), (copy_bytes, 1)),
        )

    def load_b_packed_word(local_channel, first_k, hot_b=False):
        packed_group_view = b_word_tile(b_packed_buffer, local_channel, first_k, 8, 4)
        thread_copy = b_packed_copy.get_slice(local_channel)
        packed_source = thread_copy.partition_S(packed_group_view)
        packed_registers = fx.make_fragment_like(packed_source)
        if fx.const_expr(FIXED_STAGING):
            fx.copy(b_packed_load, packed_source, packed_registers)
        else:
            if fx.const_expr(hot_b):
                fx.copy(b_packed_hot_load, packed_source, packed_registers)
            else:
                fx.copy(b_packed_load, packed_source, packed_registers)
        word = fx.Uint32(0)
        for byte_slot in fx.range_constexpr(4):
            byte = fx.Uint8(packed_registers[byte_slot]).to(fx.Uint32)
            word = word | (byte << (8 * byte_slot))
        if fx.const_expr(not FIXED_STAGING):
            if fx.const_expr(k % 8):
                valid_tail_word = first_k == (k // 8) * 8
                word = valid_tail_word.select(word & PARTIAL_WORD_MASK, word)
        return word

    def load_b_scale(local_channel, first_k, hot_b=False):
        scale_group_view = b_word_tile(
            b_scales_buffer, local_channel, first_k, MX_BLOCK_K, 1
        )
        thread_copy = b_scale_copy.get_slice(local_channel)
        scale_source = thread_copy.partition_S(scale_group_view)
        scale_register = fx.make_fragment_like(scale_source)
        if fx.const_expr(FIXED_STAGING):
            fx.copy(b_scale_load, scale_source, scale_register)
        else:
            if fx.const_expr(hot_b):
                fx.copy(b_scale_hot_load, scale_source, scale_register)
            else:
                fx.copy(b_scale_load, scale_source, scale_register)
        return fx.Uint8(scale_register[0])

    def prefetch_b_for_registers(stage_first_k):
        if fx.const_expr(FIXED_STAGING):
            if fx.const_expr(LAST_SPLIT_PARTIAL_BYPASS):
                for column_slot in fx.range_constexpr(B_COLUMNS_PER_THREAD):
                    local_channel = b_first_column + column_slot * MMA_N * WAVES_N
                    for scale_slot in fx.range_constexpr(B_REGISTER_SCALE_SLOTS):
                        first_k = stage_first_k + scale_slot * B_REGISTER_ROWS_PER_SCALE
                        b_scale_register_fragment[
                            column_slot * B_REGISTER_SCALE_SLOTS + scale_slot
                        ] = load_b_scale(local_channel, first_k)

                    for word_slot in fx.range_constexpr(B_REGISTER_WORDS_PER_COLUMN):
                        first_k = stage_first_k + word_slot * 8
                        b_packed_register_fragment[
                            column_slot * B_REGISTER_WORDS_PER_COLUMN + word_slot
                        ] = load_b_packed_word(local_channel, first_k)
            else:
                if fx.const_expr(COOPERATIVE_DIRECT_B):
                    assert STAGE_K == 32 and B_COLUMNS_PER_THREAD == 2 and WAVES_N in (1, 2) and WAVES_M == 1
                    if fx.const_expr(WAVES_N == 1):
                        local_channel = thread_id_in_wave_group % 32
                    else:
                        local_channel = b_first_column + ((thread_id_in_wave_group % 32) // 16) * MMA_N * WAVES_N
                    b_scale_register_fragment[0] = load_b_scale(local_channel, stage_first_k)
                    for word_slot in fx.range_constexpr(4):
                        b_packed_register_fragment[word_slot] = load_b_packed_word(local_channel, stage_first_k + word_slot * 8)
                else:
                    for column_slot in fx.range_constexpr(B_COLUMNS_PER_THREAD):
                        local_channel = b_first_column + column_slot * MMA_N * WAVES_N
                        for scale_slot in fx.range_constexpr(B_REGISTER_SCALE_SLOTS):
                            first_k = stage_first_k + scale_slot * B_REGISTER_ROWS_PER_SCALE
                            scale = load_b_scale(local_channel, first_k)
                            b_scale_register_fragment[
                                column_slot * B_REGISTER_SCALE_SLOTS + scale_slot
                            ] = scale
                            for word_in_scale in fx.range_constexpr(B_REGISTER_WORDS_PER_SCALE):
                                word_slot = scale_slot * B_REGISTER_WORDS_PER_SCALE + word_in_scale
                                word_first_k = stage_first_k + word_slot * 8
                                b_packed_register_fragment[
                                    column_slot * B_REGISTER_WORDS_PER_COLUMN + word_slot
                                ] = load_b_packed_word(local_channel, word_first_k)
        else:
            for column_slot in fx.range_constexpr(B_COLUMNS_PER_THREAD):
                local_channel = b_first_column + column_slot * MMA_N * WAVES_N
                for scale_slot in fx.range_constexpr(B_REGISTER_SCALE_SLOTS):
                    first_k = stage_first_k + scale_slot * B_REGISTER_ROWS_PER_SCALE
                    b_scale_register_fragment[
                        column_slot * B_REGISTER_SCALE_SLOTS + scale_slot
                    ] = load_b_scale(local_channel, first_k)

                for word_slot in fx.range_constexpr(B_REGISTER_WORDS_PER_COLUMN):
                    first_k = stage_first_k + word_slot * 8
                    b_packed_register_fragment[
                        column_slot * B_REGISTER_WORDS_PER_COLUMN + word_slot
                    ] = load_b_packed_word(local_channel, first_k)

    if fx.const_expr(FIXED_STAGING):
        def prefetch_b_for_lds_fixed(stage_first_k, hot_b=False):
            for slot in fx.range_constexpr(WORDS_PER_THREAD):
                word = slot * THREADS_PER_GROUP + thread_id_in_wave_group
                local_channel, word_in_row = _word_coordinates(word, GROUP_TILE_N)
                first_k = stage_first_k + word_in_row * 8
                b_packed_staging_fragment[slot] = load_b_packed_word(local_channel, first_k)
                b_scale_staging_fragment[slot] = load_b_scale(local_channel, first_k)

        def load_nonempty_stage_fixed(tile_k, hot_b=False):
            a_block_view = fx.slice(a_block_tiles, (None, None, block_row, tile_k))
            a_group_tiles = fx.flat_divide(a_block_view, (GROUP_TILE_M, STAGE_K))
            a_group_view = fx.slice(a_group_tiles, (None, None, group_row, 0))
            a_source = a_global_thread_copy.partition_S(a_group_view)
            stage_first_k = tile_k * STAGE_K
            if fx.const_expr(RIGHT_IN_REGISTERS):
                prefetch_b_for_registers(stage_first_k)
            else:
                prefetch_b_for_lds_fixed(stage_first_k)
            if fx.const_expr(HAS_K_TAIL):
                # A's extra K columns can alias the next row, including nonfinite values.
                is_k_tail = tile_k == REAL_K_STAGES - 1
                tail = scf.IfOp(is_k_tail.ir_value(), [], has_else=True)
                with ir.InsertionPoint(tail.then_block):
                    coordinate_block = fx.slice(
                        a_coordinate_tiles, (None, None, block_row, tile_k)
                    )
                    coordinate_groups = fx.flat_divide(
                        coordinate_block, (GROUP_TILE_M, STAGE_K)
                    )
                    group_coordinates = fx.slice(
                        coordinate_groups, (None, None, group_row, 0)
                    )
                    a_global_destination.fill(0)
                    thread_coordinates = a_global_thread_copy.partition_S(group_coordinates)
                    _copy_valid_columns(
                        a_gmem_load,
                        a_source,
                        a_global_destination,
                        thread_coordinates,
                        k,
                        8,
                    )
                    scf.yield_([])
                with ir.InsertionPoint(tail.else_block):
                    fx.copy(a_gmem_load, a_source, a_global_destination)
                    scf.yield_([])
            else:
                fx.copy(a_gmem_load, a_source, a_global_destination)

        def load_stage_fixed(tile_k, hot_b=False):
            if fx.const_expr(HAS_EMPTY_K_STAGES):
                # Check the stage before slicing. A singleton K-stage stride can be zero.
                stage_exists = tile_k < REAL_K_STAGES
                a_global_destination.fill(0)
                if fx.const_expr(RIGHT_IN_REGISTERS):
                    b_packed_register_fragment.fill(0)
                    b_scale_register_fragment.fill(0)
                else:
                    b_packed_staging_fragment.fill(0)
                    b_scale_staging_fragment.fill(0)
                if stage_exists:
                    load_nonempty_stage_fixed(tile_k)
            else:
                load_nonempty_stage_fixed(tile_k)

    else:
        def prefetch_b_for_lds(stage_first_k, hot_b):
            for slot in fx.range_constexpr(WORDS_PER_THREAD):
                word = slot * THREADS_PER_GROUP + thread_id_in_wave_group
                local_channel, word_in_row = _word_coordinates(word, GROUP_TILE_N)
                first_k = stage_first_k + word_in_row * 8
                b_packed_staging_fragment[slot] = load_b_packed_word(local_channel, first_k, hot_b)
                # With shared scales the first word of each channel supplies
                # the scale for all its remaining words in the stage.
                if fx.const_expr(not SHARED_LDS_SCALE_TABLE or slot < GROUP_TILE_N // THREADS_PER_GROUP):
                    b_scale_staging_fragment[slot] = load_b_scale(local_channel, first_k, hot_b)

        def load_nonempty_stage(tile_k, hot_b):
            a_block_view = fx.slice(a_block_tiles, (None, None, block_row, tile_k))
            a_group_tiles = fx.flat_divide(a_block_view, (GROUP_TILE_M, STAGE_K))
            a_group_view = fx.slice(a_group_tiles, (None, None, group_row, 0))
            a_source = a_global_thread_copy.partition_S(a_group_view)

            stage_first_k = tile_k * STAGE_K
            if fx.const_expr(RIGHT_IN_REGISTERS):
                prefetch_b_for_registers(stage_first_k)
            else:
                prefetch_b_for_lds(stage_first_k, hot_b)

            if fx.const_expr(HAS_K_TAIL):
                # A's extra K columns can alias the next row, including nonfinite values.
                is_k_tail = tile_k == REAL_K_STAGES - 1
                tail = scf.IfOp(is_k_tail.ir_value(), [], has_else=True)
                with ir.InsertionPoint(tail.then_block):
                    coordinate_block = fx.slice(
                        a_coordinate_tiles, (None, None, block_row, tile_k)
                    )
                    coordinate_groups = fx.flat_divide(
                        coordinate_block, (GROUP_TILE_M, STAGE_K)
                    )
                    group_coordinates = fx.slice(
                        coordinate_groups, (None, None, group_row, 0)
                    )
                    a_global_destination.fill(0)
                    if fx.const_expr(k % STAGE_K >= 8):
                        thread_coordinates = a_global_thread_copy.partition_S(
                            group_coordinates
                        )
                        _copy_valid_columns(
                            a_gmem_load,
                            a_source,
                            a_global_destination,
                            thread_coordinates,
                            k,
                            8,
                        )
                    _copy_tail_segments(
                        LEFT_TAIL_SEGMENTS,
                        LEFT_CACHE_MODIFIER,
                        make_a_global_copy,
                        a_group_view,
                        group_coordinates,
                        a_staging_fragment,
                    )
                    scf.yield_([])
                with ir.InsertionPoint(tail.else_block):
                    fx.copy(a_gmem_load, a_source, a_global_destination)
                    scf.yield_([])
            else:
                fx.copy(a_gmem_load, a_source, a_global_destination)
        def load_stage(tile_k, hot_b):
            if fx.const_expr(HAS_EMPTY_K_STAGES):
                # Check the stage before slicing. A singleton K-stage stride can be zero.
                stage_exists = tile_k < REAL_K_STAGES
                a_global_destination.fill(0)
                if fx.const_expr(RIGHT_IN_REGISTERS):
                    b_packed_register_fragment.fill(0)
                    b_scale_register_fragment.fill(0)
                else:
                    b_packed_staging_fragment.fill(0)
                    b_scale_staging_fragment.fill(0)
                if stage_exists:
                    load_nonempty_stage(tile_k, hot_b)
            else:
                load_nonempty_stage(tile_k, hot_b)
    def b_stage_word_view(word):
        row, word_in_row = _word_coordinates(word, GROUP_TILE_N)
        if fx.const_expr(B_ROWS_ARE_FACTORED):
            return fx.slice(b_lds_words, (row, None, 0, word_in_row))
        offset = row * (STAGE_K + B_ROW_PADDING) + word_in_row * 8
        return fx.make_view(
            fx.get_iter(b_group_staging_view) + offset, fx.make_layout(8, 1)
        )

    def publish_b_to_registers():
        for column_slot in fx.range_constexpr(B_COLUMNS_PER_THREAD):
            for scale_slot in fx.range_constexpr(B_REGISTER_SCALE_SLOTS):
                scale_byte = fx.Uint8(
                    b_scale_register_fragment[
                        column_slot * B_REGISTER_SCALE_SLOTS + scale_slot
                    ]
                ).to(fx.Int32)
                tables = _register_bf16_tables(scale_byte)
                for word_in_scale in fx.range_constexpr(B_REGISTER_WORDS_PER_SCALE):
                    word_slot = scale_slot * B_REGISTER_WORDS_PER_SCALE + word_in_scale
                    b_packed_word = fx.Uint32(
                        b_packed_register_fragment[
                            column_slot * B_REGISTER_WORDS_PER_COLUMN + word_slot
                        ]
                    )
                    values = _decode_bf16_word(b_packed_word, tables)
                    for value_id in fx.range_constexpr(8):
                        local_k = word_slot * 8 + value_id
                        b_compute_fragment[
                            (local_k % MMA_K, column_slot, local_k // MMA_K)
                        ] = values[value_id]

    if fx.const_expr(FIXED_STAGING):
        if fx.const_expr(not LAST_SPLIT_PARTIAL_BYPASS):
            def cooperative_tables():
                return _register_bf16_tables(fx.Uint8(b_scale_register_fragment[0]).to(fx.Int32))
            def decode_cooperative_slice(k_slice, tables):
                lane_column = thread_id_in_wave_group % 16
                for word_in_slice in fx.range_constexpr(2):
                    packed_word = fx.Uint32(b_packed_register_fragment[k_slice * 2 + word_in_slice])
                    decoded = _decode_bf16_word(packed_word, tables).bitcast(fx.Uint32)
                    if fx.const_expr(WAVES_N == 1):
                        first_half = thread_id_in_wave_group < 16
                    else:
                        first_half = thread_id_in_wave_group % 32 < 16
                    for pair in fx.range_constexpr(4):
                        own = fx.Uint32(decoded[pair])
                        raw = own.ir_value()
                        other = fx.Uint32(fx.rocdl.permlanex16(
                            raw.type, raw, raw, fx.Int32(0x76543210).ir_value(),
                            fx.Int32(-0x01234568).ir_value(), False, False,
                        ))
                        for column_slot in fx.range_constexpr(2):
                            if fx.const_expr(column_slot == 0):
                                value = first_half.select(own, other)
                            else:
                                value = first_half.select(other, own)
                            halves = Vector.from_elements([value], fx.Uint32).bitcast(fx.BFloat16)
                            for j in fx.range_constexpr(2):
                                b_compute_fragment[(word_in_slice * 8 + pair * 2 + j, column_slot, k_slice)] = halves[j]
            def decode_b_register_slice(k_slice):
                # Decode one K16 half of a loaded direct-B stage.
                for column_slot in fx.range_constexpr(B_COLUMNS_PER_THREAD):
                    scale_byte = fx.Uint8(
                        b_scale_register_fragment[column_slot * B_REGISTER_SCALE_SLOTS + k_slice * MMA_K // B_REGISTER_ROWS_PER_SCALE]
                    ).to(fx.Int32)
                    tables = _register_bf16_tables(scale_byte)
                    for word_in_slice in fx.range_constexpr(2):
                        word_slot = k_slice * 2 + word_in_slice
                        packed_word = fx.Uint32(
                            b_packed_register_fragment[
                                column_slot * B_REGISTER_WORDS_PER_COLUMN + word_slot
                            ]
                        )
                        values = _decode_bf16_word(packed_word, tables)
                        for value_id in fx.range_constexpr(8):
                            local_k = word_slot * 8 + value_id
                            b_compute_fragment[
                                (local_k % MMA_K, column_slot, local_k // MMA_K)
                            ] = values[value_id]

    if fx.const_expr(SHARED_LDS_SCALE_TABLE):
        CHANNELS_PER_LANE = GROUP_TILE_N // THREADS_PER_GROUP

        def publish_channel(buffer_slot, channel, scale, tables):
            for kword in fx.range_constexpr(STAGE_K // 8):
                slot = channel + CHANNELS_PER_LANE * kword
                word = slot * THREADS_PER_GROUP + thread_id_in_wave_group
                packed = fx.Uint32(b_packed_staging_fragment[slot])
                fragment = fx.make_rmem_tensor(8, fx.BFloat16)
                if fx.const_expr(tables is None):
                    values = _decode_edge_word(packed, scale)
                    for value_id in fx.range_constexpr(8):
                        fragment[value_id] = values[value_id]
                else:
                    fragment.store(_decode_bf16_word(packed, tables))
                destination = _slot_view(b_stage_word_view(word), buffer_slot, B_SLOT_STRIDE)
                fx.copy(copy_128b, fragment, destination)

    def publish_b_to_lds(buffer_slot):
        if fx.const_expr(FIXED_STAGING):
            for slot in fx.range_constexpr(WORDS_PER_THREAD):
                word = slot * THREADS_PER_GROUP + thread_id_in_wave_group
                b_packed_word = fx.Uint32(b_packed_staging_fragment[slot])
                scale_byte = fx.Uint8(b_scale_staging_fragment[slot]).to(fx.Int32)
                b_decoded_fragment = fx.make_rmem_tensor(8, fx.BFloat16)
                _decode_mxfp4_word(b_packed_word, scale_byte, b_decoded_fragment)
                b_lds_destination = _slot_view(
                    b_stage_word_view(word), buffer_slot, B_SLOT_STRIDE
                )
                fx.copy(copy_128b, b_decoded_fragment, b_lds_destination)
        else:
            if fx.const_expr(SHARED_LDS_SCALE_TABLE):
                for channel in fx.range_constexpr(CHANNELS_PER_LANE):
                    scale = fx.Uint8(b_scale_staging_fragment[channel]).to(fx.Int32)
                    if fx.const_expr(HOIST_B_SCALE_GUARD):
                        tables = _checked_bf16_tables(scale, SPLIT_K == 2 and STAGE_K == 32)
                        publish_channel(buffer_slot, channel, scale, tables)
                    else:
                        normal = (scale >= 2) & (scale <= 252)
                        decode = scf.IfOp(normal.ir_value(), [], has_else=True)
                        with ir.InsertionPoint(decode.then_block):
                            publish_channel(buffer_slot, channel, scale, _bf16_tables(scale))
                            scf.yield_([])
                        with ir.InsertionPoint(decode.else_block):
                            publish_channel(buffer_slot, channel, scale, None)
                            scf.yield_([])
            else:
                for slot in fx.range_constexpr(WORDS_PER_THREAD):
                    word = slot * THREADS_PER_GROUP + thread_id_in_wave_group
                    b_packed_word = fx.Uint32(b_packed_staging_fragment[slot])
                    scale_byte = fx.Uint8(b_scale_staging_fragment[slot]).to(fx.Int32)
                    b_decoded_fragment = fx.make_rmem_tensor(8, fx.BFloat16)
                    if fx.const_expr(HOIST_B_SCALE_GUARD):
                        b_decoded_fragment.store(_decode_bf16_word(b_packed_word, _register_bf16_tables(scale_byte)))
                    else:
                        _decode_mxfp4_word(b_packed_word, scale_byte, b_decoded_fragment)
                    b_lds_destination = _slot_view(
                        b_stage_word_view(word), buffer_slot, B_SLOT_STRIDE
                    )
                    fx.copy(copy_128b, b_decoded_fragment, b_lds_destination)

    def publish_stage(buffer_slot):
        if fx.const_expr(LEFT_IN_REGISTERS):
            # Make the prefetched A stage current within each lane.
            fx.copy(copy_16b, a_staging_fragment, a_compute_fragment)
        else:
            a_lds_destination = _slot_view(
                a_staging_destination, buffer_slot, A_SLOT_STRIDE
            )
            fx.copy(copy_128b, a_staging_fragment, a_lds_destination)
        if fx.const_expr(FIXED_STAGING):
            if fx.const_expr(LAST_SPLIT_PARTIAL_BYPASS):
                if fx.const_expr(RIGHT_IN_REGISTERS):
                    publish_b_to_registers()
                else:
                    publish_b_to_lds(buffer_slot)
            else:
                if fx.const_expr(RIGHT_IN_REGISTERS):
                    if fx.const_expr(not B_DECODE_INTERLEAVE):
                        publish_b_to_registers()
                else:
                    publish_b_to_lds(buffer_slot)
        else:
            if fx.const_expr(RIGHT_IN_REGISTERS):
                publish_b_to_registers()
            else:
                publish_b_to_lds(buffer_slot)
        lds_barrier()

    if fx.const_expr(FIXED_STAGING):
        if fx.const_expr(not LAST_SPLIT_PARTIAL_BYPASS):
            def compute_stage_inner(buffer_slot, inner_k):
                if fx.const_expr(not RIGHT_IN_REGISTERS):
                    b_slot_tiled = _slot_view(b_group_staging_tiled, buffer_slot, B_SLOT_STRIDE)
                if fx.const_expr(not LEFT_IN_REGISTERS):
                    a_slot_tiled = _slot_view(a_group_staging_tiled, buffer_slot, A_SLOT_STRIDE)
                if fx.const_expr(LEFT_IN_REGISTERS):
                    a_source = fx.slice(a_compute_tiled, (None, None, None, 0, 0, inner_k))
                else:
                    a_mma_view = fx.slice(a_slot_tiled, (None, None, 0, inner_k))
                    a_source = a_lds2reg_thread_copy.partition_S(a_mma_view)
                if fx.const_expr(RIGHT_IN_REGISTERS):
                    b_source = fx.slice(b_compute_tiled, (None, None, None, 0, 0, inner_k))
                else:
                    b_mma_view = fx.slice(b_slot_tiled, (None, None, 0, inner_k))
                    b_source = b_lds2reg_thread_copy.partition_S(b_mma_view)
                fx.copy(copy_16b, a_source, a_r_destination)
                fx.copy(copy_16b, b_source, b_r_destination)
                fx.gemm(mma_atom, c_accum, a_r_tile, b_r_tile, c_accum)
    if fx.const_expr(STAGGER_A):
        a_next = fx.flat_divide(
            a_staging_fragment, (MMA_K, GROUP_TILE_M // (MMA_M * WAVES_M), 1)
        )

        def load_next_a(tile_k, inner_k):
            block = fx.slice(a_block_tiles, (None, None, block_row, tile_k))
            chunks = fx.flat_divide(block, (GROUP_TILE_M, MMA_K))
            chunk = fx.slice(chunks, (None, None, group_row, inner_k))
            destination = fx.slice(a_next, (None, None, None, 0, 0, inner_k))
            fx.copy(
                a_gmem_load,
                a_global_thread_copy.partition_S(chunk),
                a_global_thread_copy.retile(destination),
            )

    def compute_stage(buffer_slot, next_tile=None):
        if fx.const_expr(FIXED_STAGING):
            if fx.const_expr(LAST_SPLIT_PARTIAL_BYPASS):
                if fx.const_expr(not RIGHT_IN_REGISTERS):
                    b_slot_tiled = _slot_view(b_group_staging_tiled, buffer_slot, B_SLOT_STRIDE)
                if fx.const_expr(not LEFT_IN_REGISTERS):
                    a_slot_tiled = _slot_view(a_group_staging_tiled, buffer_slot, A_SLOT_STRIDE)
                for inner_k in fx.range_constexpr(STAGE_K // MMA_K):
                    if fx.const_expr(LEFT_IN_REGISTERS):
                        # Keep the three inner axes that match a_r_tile. The outer
                        # register-slot and M axes have one tile each, so only K varies.
                        # The copy below moves this chunk into a_r_tile within the lane.
                        a_source = fx.slice(a_compute_tiled, (None, None, None, 0, 0, inner_k))
                    else:
                        a_mma_view = fx.slice(a_slot_tiled, (None, None, 0, inner_k))
                        a_source = a_lds2reg_thread_copy.partition_S(a_mma_view)
                    if fx.const_expr(RIGHT_IN_REGISTERS):
                        b_source = fx.slice(b_compute_tiled, (None, None, None, 0, 0, inner_k))
                    else:
                        b_mma_view = fx.slice(b_slot_tiled, (None, None, 0, inner_k))
                        b_source = b_lds2reg_thread_copy.partition_S(b_mma_view)
                    fx.copy(copy_16b, a_source, a_r_destination)
                    fx.copy(copy_16b, b_source, b_r_destination)
                    fx.gemm(mma_atom, c_accum, a_r_tile, b_r_tile, c_accum)
            else:
                for inner_k in fx.range_constexpr(STAGE_K // MMA_K):
                    compute_stage_inner(buffer_slot, inner_k)
        else:
            if fx.const_expr(not RIGHT_IN_REGISTERS):
                b_slot_tiled = _slot_view(b_group_staging_tiled, buffer_slot, B_SLOT_STRIDE)
            if fx.const_expr(not LEFT_IN_REGISTERS):
                a_slot_tiled = _slot_view(a_group_staging_tiled, buffer_slot, A_SLOT_STRIDE)
            for inner_k in fx.range_constexpr(STAGE_K // MMA_K):
                if fx.const_expr(LEFT_IN_REGISTERS):
                    # Keep the three inner axes that match a_r_tile. The outer
                    # register-slot and M axes have one tile each, so only K varies.
                    # The copy below moves this chunk into a_r_tile within the lane.
                    a_source = fx.slice(a_compute_tiled, (None, None, None, 0, 0, inner_k))
                else:
                    a_mma_view = fx.slice(a_slot_tiled, (None, None, 0, inner_k))
                    a_source = a_lds2reg_thread_copy.partition_S(a_mma_view)
                if fx.const_expr(RIGHT_IN_REGISTERS):
                    b_source = fx.slice(b_compute_tiled, (None, None, None, 0, 0, inner_k))
                else:
                    b_mma_view = fx.slice(b_slot_tiled, (None, None, 0, inner_k))
                    b_source = b_lds2reg_thread_copy.partition_S(b_mma_view)
                fx.copy(copy_16b, a_source, a_r_destination)
                if fx.const_expr(STAGGER_A and next_tile is not None):
                    load_next_a(next_tile, inner_k)
                fx.copy(copy_16b, b_source, b_r_destination)
                fx.gemm(mma_atom, c_accum, a_r_tile, b_r_tile, c_accum)
                if fx.const_expr(STAGGER_A):
                    # fx.copy has no scheduling fence. Keep the two K16
                    # loads apart so the entire next tile is never live here.
                    fx.rocdl.sched_barrier(0)

    tiles_per_split = fx.ceildiv(k, STAGE_K * SPLIT_K).value
    initial_tile_k = split_id * tiles_per_split
    if fx.const_expr(FIXED_STAGING):
        load_stage_fixed(initial_tile_k)
    else:
        load_stage(initial_tile_k, RIGHT_CACHE_HOT_STAGES > 0)
    publish_stage(0)
    if fx.const_expr(FIXED_STAGING):
        if fx.const_expr(not LAST_SPLIT_PARTIAL_BYPASS):
            if fx.const_expr(COOPERATIVE_DIRECT_B):
                tables = cooperative_tables()
                for inner_k in fx.range_constexpr(STAGE_K // MMA_K):
                    decode_cooperative_slice(inner_k, tables)
            elif fx.const_expr(B_DECODE_INTERLEAVE):
                for inner_k in fx.range_constexpr(STAGE_K // MMA_K):
                    decode_b_register_slice(inner_k)
        def advance_fixed(relative_tile, slot_tile, phase=False):
            load_stage_fixed(initial_tile_k + relative_tile)
            if fx.const_expr(LAST_SPLIT_PARTIAL_BYPASS):
                compute_stage(_lds_slot(slot_tile - 1, LDS_BUFFERS))
            else:
                if fx.const_expr(COOPERATIVE_DIRECT_B):
                    tables = cooperative_tables()
                    current_slot = _lds_slot(slot_tile - 1, LDS_BUFFERS)
                    for inner_k in fx.range_constexpr(STAGE_K // MMA_K):
                        compute_stage_inner(current_slot, inner_k)
                        decode_cooperative_slice(inner_k, tables)
                elif fx.const_expr(B_DECODE_INTERLEAVE):
                    current_slot = _lds_slot(slot_tile - 1, LDS_BUFFERS)
                    for inner_k in fx.range_constexpr(STAGE_K // MMA_K):
                        compute_stage_inner(current_slot, inner_k)
                        decode_b_register_slice(inner_k)
                else:
                    compute_stage(_lds_slot(slot_tile - 1, LDS_BUFFERS))
            if fx.const_expr(LDS_BUFFERS == 1):
                # Every wave must finish reading before publication reuses this slot.
                lds_barrier()
            publish_stage(_lds_slot(slot_tile, LDS_BUFFERS))

    else:
        def advance(relative_tile, slot_tile, phase):
            # The unroll contains a whole cache-hint period, so no runtime branch is needed.
            next_tile = initial_tile_k + relative_tile
            hot_b = phase % RIGHT_CACHE_PHASE_LENGTH < RIGHT_CACHE_HOT_STAGES
            if fx.const_expr(STAGGER_A):
                prefetch_b_for_lds(next_tile * STAGE_K, hot_b)
            else:
                load_stage(next_tile, hot_b)
            if fx.const_expr(FENCE_STAGE_LOADS):
                # Bound the overlap of prefetched values and the live WMMA fragments.
                fx.rocdl.sched_barrier(0)
            compute_stage(_lds_slot(slot_tile - 1, LDS_BUFFERS), next_tile)
            if fx.const_expr(LDS_BUFFERS == 1):
                # Every wave must finish reading before publication reuses this slot.
                lds_barrier()
            publish_stage(_lds_slot(slot_tile, LDS_BUFFERS))
    last_tile = tiles_per_split - 1
    full_groups, tail_stages = divmod(last_tile, K_UNROLL)
    if fx.const_expr(FIXED_STAGING):
        for group_k in range(full_groups):
            for step in fx.range_constexpr(K_UNROLL):
                relative_tile = group_k * K_UNROLL + step + 1
                if fx.const_expr(K_UNROLL % LDS_BUFFERS == 0):
                    # Each group repeats the same slot cycle with constant offsets.
                    advance_fixed(relative_tile, step + 1)
                else:
                    advance_fixed(relative_tile, relative_tile)
        for tail in fx.range_constexpr(tail_stages):
            relative_tile = full_groups * K_UNROLL + tail + 1
            advance_fixed(relative_tile, relative_tile)
    else:
        for group_k in range(full_groups):
            for step in fx.range_constexpr(K_UNROLL):
                relative_tile = group_k * K_UNROLL + step + 1
                if fx.const_expr(K_UNROLL % LDS_BUFFERS == 0):
                    # Each group repeats the same slot cycle with constant offsets.
                    advance(relative_tile, step + 1, step + 1)
                else:
                    advance(relative_tile, relative_tile, step + 1)
        for tail in fx.range_constexpr(tail_stages):
            relative_tile = full_groups * K_UNROLL + tail + 1
            advance(relative_tile, relative_tile, tail + 1)
    compute_stage(_lds_slot(last_tile, LDS_BUFFERS))
    lds_barrier()
    def store_output():
        c_registers = fx.make_rmem_tensor(c_accum.layout, fx.BFloat16)
        for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
            c_registers[slot] = c_accum[slot].to(fx.BFloat16)
        gmem_store_16b = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), fx.BFloat16)
        reg2gmem_copy_plan = fx.make_tiled_copy_C(gmem_store_16b, mma)
        reg2gmem_thread_copy = reg2gmem_copy_plan.get_slice(thread_id_in_wave_group)
        reg2gmem_source = reg2gmem_thread_copy.retile(c_registers)
        reg2gmem_dest = reg2gmem_thread_copy.partition_D(c_group_view)
        if fx.const_expr(HAS_N_TAIL):
            complete_n = (output_group_col + 1) * GROUP_TILE_N <= n
            n_tile = scf.IfOp(complete_n.ir_value(), [], has_else=True)
            with ir.InsertionPoint(n_tile.then_block):
                fx.copy(gmem_store_16b, reg2gmem_source, reg2gmem_dest)
                scf.yield_([])
            with ir.InsertionPoint(n_tile.else_block):
                coordinate_block = fx.slice(
                    c_coordinate_tiles, (None, None, block_row, block_col)
                )
                coordinate_groups = fx.flat_divide(
                    coordinate_block, (GROUP_TILE_M, GROUP_TILE_N)
                )
                group_coordinates = fx.slice(
                    coordinate_groups, (None, None, group_row, group_col)
                )
                output_thread_coordinates = reg2gmem_thread_copy.partition_D(
                    group_coordinates
                )
                _copy_valid_columns(
                    gmem_store_16b,
                    reg2gmem_source,
                    reg2gmem_dest,
                    output_thread_coordinates,
                    n,
                    1,
                )
                scf.yield_([])
        else:
            fx.copy(gmem_store_16b, reg2gmem_source, reg2gmem_dest)

    if fx.const_expr(FIXED_STAGING):
        if fx.const_expr(LAST_SPLIT_PARTIAL_BYPASS):
            if SPLIT_K == 1:
                store_output()
            else:
                # Split peers share one counter per output-thread. In bypass mode the
                # low 16 bits reserve a unique ticket; high 16 bits count published
                # FP32 partials. The last ticket keeps its accumulator in registers and
                # acquire-waits for all earlier stores before reducing them.
                tile_values = GROUP_TILE_M * GROUP_TILE_N
                thread_offset = thread_id_in_wave_group * ACCUMULATOR_VALUES
                partial_offset = (
                    flat_group_id * SPLIT_K + split_id
                ) * tile_values + thread_offset
                partial_view = fx.make_view(
                    fx.get_iter(partials) + partial_offset, c_accum.layout
                )
                copy_128b_f32 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
                counter_ptr = (
                    fx.get_iter(counters)
                    + flat_group_id * THREADS_PER_GROUP
                    + thread_id_in_wave_group
                )
                own_partial = fx.make_fragment_like(c_accum)
                if fx.const_expr(LAST_SPLIT_PARTIAL_BYPASS):
                    for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
                        own_partial[slot] = c_accum[slot]
                    ticket = fx.atomic_add(
                        counter_ptr,
                        1,
                        ordering=fx.AtomicOrdering.AcqRel,
                        syncscope=fx.rocdl.SyncScope.Agent,
                    )
                    last_arrival = (ticket & 0xFFFF) == SPLIT_K - 1
                    if not last_arrival:
                        fx.copy(copy_128b_f32, c_accum, partial_view)
                        fx.atomic_add(
                            counter_ptr,
                            1 << 16,
                            ordering=fx.AtomicOrdering.Release,
                            syncscope=fx.rocdl.SyncScope.Agent,
                        )
                    else:
                        published = fx.Int32(fx.generic_load(
                            counter_ptr,
                            volatile=True,
                            memory_order=fx.AtomicOrdering.Acquire,
                            syncscope=fx.rocdl.SyncScope.Agent,
                        ))
                        while (published >> 16) != SPLIT_K - 1:
                            fx.rocdl.s_sleep(1)
                            published = fx.Int32(fx.generic_load(
                                counter_ptr,
                                volatile=True,
                                memory_order=fx.AtomicOrdering.Acquire,
                                syncscope=fx.rocdl.SyncScope.Agent,
                            ))
                else:
                    # Original protocol: publish each partial before announcing arrival.
                    fx.copy(copy_128b_f32, c_accum, partial_view)
                    arrived = fx.atomic_add(
                        counter_ptr,
                        1,
                        ordering=fx.AtomicOrdering.AcqRel,
                        syncscope=fx.rocdl.SyncScope.Agent,
                    )
                    last_arrival = arrived == SPLIT_K - 1

                finalizer = scf.IfOp(last_arrival.ir_value(), [], has_else=False)
                with ir.InsertionPoint(finalizer.then_block):
                    c_accum.fill(0)
                    partial_registers = fx.make_fragment_like(c_accum)
                    def load_partial(part):
                        source_offset = (
                            flat_group_id * SPLIT_K + part
                        ) * tile_values + thread_offset
                        partial_source = fx.make_view(
                            fx.get_iter(partials) + source_offset, c_accum.layout
                        )
                        loaded = fx.make_fragment_like(c_accum)
                        fx.copy(copy_128b_f32, partial_source, loaded)
                        return loaded

                    if fx.const_expr(TWO_ACCUMULATOR_REDUCTION):
                        alternate_accum = fx.make_fragment_like(c_accum)
                        alternate_accum.fill(0)
                        for part in fx.range_constexpr(SPLIT_K):
                            if fx.const_expr(LAST_SPLIT_PARTIAL_BYPASS):
                                if part == split_id:
                                    for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
                                        partial_registers[slot] = own_partial[slot]
                                else:
                                    loaded = load_partial(part)
                                    for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
                                        partial_registers[slot] = loaded[slot]
                            else:
                                partial_registers = load_partial(part)
                            if fx.const_expr(part % 2 == 0):
                                for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
                                    c_accum[slot] = c_accum[slot] + partial_registers[slot]
                            else:
                                for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
                                    alternate_accum[slot] = alternate_accum[slot] + partial_registers[slot]
                        for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
                            c_accum[slot] = c_accum[slot] + alternate_accum[slot]
                    else:
                        for part in fx.range_constexpr(SPLIT_K):
                            if fx.const_expr(LAST_SPLIT_PARTIAL_BYPASS):
                                if part == split_id:
                                    for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
                                        partial_registers[slot] = own_partial[slot]
                                else:
                                    loaded = load_partial(part)
                                    for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
                                        partial_registers[slot] = loaded[slot]
                            else:
                                partial_registers = load_partial(part)
                            for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
                                c_accum[slot] = c_accum[slot] + partial_registers[slot]
                    store_output()
                    # Clear only after all split peers have finished using this counter.
                    fx.generic_store(
                        counter_ptr,
                        fx.Int32(0),
                        memory_order=fx.AtomicOrdering.Release,
                        syncscope=fx.rocdl.SyncScope.Agent,
                    )
                    scf.yield_([])
        else:
            if SPLIT_K == 1:
                store_output()
            else:
                # Publish each thread's FP32 slots to the group's distinct split plane.
                tile_values = GROUP_TILE_M * GROUP_TILE_N
                thread_offset = thread_id_in_wave_group * ACCUMULATOR_VALUES
                partial_offset = (
                    flat_group_id * SPLIT_K + split_id
                ) * tile_values + thread_offset
                partial_view = fx.make_view(
                    fx.get_iter(partials) + partial_offset, c_accum.layout
                )
                copy_128b_f32 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
                fx.copy(copy_128b_f32, c_accum, partial_view)

                # One counter per (output tile, thread), shared by its split-K peers.
                # AcqRel publishes this thread's stores and acquires all earlier arrivals.
                counter_ptr = (
                    fx.get_iter(counters)
                    + flat_group_id * THREADS_PER_GROUP
                    + thread_id_in_wave_group
                )
                arrived = fx.atomic_add(
                    counter_ptr,
                    1,
                    ordering=fx.AtomicOrdering.AcqRel,
                    syncscope=fx.rocdl.SyncScope.Agent,
                )
                last_arrival = arrived == SPLIT_K - 1
                finalizer = scf.IfOp(last_arrival.ir_value(), [], has_else=False)
                with ir.InsertionPoint(finalizer.then_block):
                    # No polling: only the last thread for these output slots reduces.
                    c_accum.fill(0)
                    partial_registers = fx.make_fragment_like(c_accum)
                    if fx.const_expr(TWO_ACCUMULATOR_REDUCTION):
                        alternate_accum = fx.make_fragment_like(c_accum)
                        alternate_accum.fill(0)
                        for part in fx.range_constexpr(SPLIT_K):
                            source_offset = (
                                flat_group_id * SPLIT_K + part
                            ) * tile_values + thread_offset
                            partial_source = fx.make_view(
                                fx.get_iter(partials) + source_offset, c_accum.layout
                            )
                            fx.copy(copy_128b_f32, partial_source, partial_registers)
                            if fx.const_expr(part % 2 == 0):
                                for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
                                    c_accum[slot] = c_accum[slot] + partial_registers[slot]
                            else:
                                for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
                                    alternate_accum[slot] = alternate_accum[slot] + partial_registers[slot]
                        for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
                            c_accum[slot] = c_accum[slot] + alternate_accum[slot]
                    else:
                        for part in fx.range_constexpr(SPLIT_K):
                            source_offset = (
                                flat_group_id * SPLIT_K + part
                            ) * tile_values + thread_offset
                            partial_source = fx.make_view(
                                fx.get_iter(partials) + source_offset, c_accum.layout
                            )
                            fx.copy(copy_128b_f32, partial_source, partial_registers)
                            for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
                                c_accum[slot] = c_accum[slot] + partial_registers[slot]
                    store_output()
                    # Same-stream launches can reuse the workspace without a clear kernel.
                    fx.generic_store(
                        counter_ptr,
                        fx.Int32(0),
                        memory_order=fx.AtomicOrdering.Release,
                        syncscope=fx.rocdl.SyncScope.Agent,
                    )
                    scf.yield_([])
    else:
        def reduce_compact_partials():
            # For a single gfx11 WMMA tile, slot i holds row 2*i + lane//16.
            live_slots = max(1, m // 2)
            active_lanes = 16 if m == 1 else 32
            tile_values = m * 16
            lane = thread_id_in_wave_group
            if fx.const_expr(COMPACT_MODE == 1):
                base_offset = (flat_group_id * SPLIT_K + split_id) * tile_values + lane
                for slot in fx.range_constexpr(live_slots):
                    offset = base_offset + slot * active_lanes
                    word = fx.make_view(fx.get_iter(partials) + offset, fx.make_layout(1, 1))
                    word[0] = c_accum[slot]
            else:
                copy_vector = fx.make_copy_atom(fx.UniversalCopy64b() if live_slots == 2 else fx.UniversalCopy128b(), fx.Float32)
                offset = (flat_group_id * SPLIT_K + split_id) * tile_values + lane * live_slots
                gmem = fx.make_view(fx.get_iter(partials) + offset, fx.make_layout(live_slots, 1))
                local = fx.make_rmem_tensor(live_slots, fx.Float32)
                for slot in fx.range_constexpr(live_slots):
                    local[slot] = c_accum[slot]
                fx.copy(copy_vector, local, gmem)

            counter_ptr = fx.get_iter(counters) + flat_group_id * THREADS_PER_GROUP + lane
            arrived = fx.atomic_add(counter_ptr, 1, ordering=fx.AtomicOrdering.AcqRel, syncscope=fx.rocdl.SyncScope.Agent)
            last = scf.IfOp((arrived == SPLIT_K - 1).ir_value(), [], has_else=False)
            with ir.InsertionPoint(last.then_block):
                c_accum.fill(0)
                alternate_accum = fx.make_fragment_like(c_accum)
                alternate_accum.fill(0)
                for part in fx.range_constexpr(SPLIT_K):
                    if fx.const_expr(COMPACT_MODE == 1):
                        for slot in fx.range_constexpr(live_slots):
                            offset = (flat_group_id * SPLIT_K + part) * tile_values + lane + slot * active_lanes
                            word = fx.make_view(fx.get_iter(partials) + offset, fx.make_layout(1, 1))
                            if fx.const_expr(part % 2 == 0):
                                c_accum[slot] = c_accum[slot] + word[0]
                            else:
                                alternate_accum[slot] = alternate_accum[slot] + word[0]
                    else:
                        offset = (flat_group_id * SPLIT_K + part) * tile_values + lane * live_slots
                        gmem = fx.make_view(fx.get_iter(partials) + offset, fx.make_layout(live_slots, 1))
                        local = fx.make_rmem_tensor(live_slots, fx.Float32)
                        fx.copy(copy_vector, gmem, local)
                        for slot in fx.range_constexpr(live_slots):
                            if fx.const_expr(part % 2 == 0):
                                c_accum[slot] = c_accum[slot] + local[slot]
                            else:
                                alternate_accum[slot] = alternate_accum[slot] + local[slot]
                for slot in fx.range_constexpr(live_slots):
                    c_accum[slot] = c_accum[slot] + alternate_accum[slot]
                store_output()
                fx.generic_store(counter_ptr,fx.Int32(0),memory_order=fx.AtomicOrdering.Release,syncscope=fx.rocdl.SyncScope.Agent)
                scf.yield_([])
        if fx.const_expr(SPLIT_K_IN_WORKGROUP):
            # Each K partition has the same thread-to-output layout. The first
            # partition already owns its contribution and only reads its peers.
            TILE_VALUES = BLOCK_M * BLOCK_N
            SCRATCH_VALUES = TILE_VALUES * (SPLIT_K - 1)
            scratch = shared.allocate(fx.Array[fx.Float32, SCRATCH_VALUES, 16]).peek()
            data = scratch.view(fx.make_layout(SCRATCH_VALUES, 1))
            thread_offset = thread_in_tile * ACCUMULATOR_VALUES
            copy_partial = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
            if split_id != 0:
                local_offset = (split_id - 1) * TILE_VALUES + thread_offset
                partial_view = fx.make_view(fx.get_iter(data) + local_offset, c_accum.layout)
                fx.copy(copy_partial, c_accum, partial_view)
            fx.barrier(address_spaces=lds_address_spaces, scope=gpu.BarrierScope.Workgroup)
            if split_id == 0:
                partial_registers = fx.make_fragment_like(c_accum)
                for part in fx.range_constexpr(SPLIT_K - 1):
                    local_offset = part * TILE_VALUES + thread_offset
                    partial_view = fx.make_view(fx.get_iter(data) + local_offset, c_accum.layout)
                    fx.copy(copy_partial, partial_view, partial_registers)
                    for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
                        c_accum[slot] = c_accum[slot] + partial_registers[slot]
                store_output()
        elif fx.const_expr(SPLIT_K == 1):
            store_output()
        elif fx.const_expr(COMPACT_MODE == 3):
            reduce_tiny_m_partials(
                c_accum, partials, counters, flat_group_id, split_id,
                thread_id_in_wave_group, m, GROUP_TILE_N, SPLIT_K, store_output,
            )
        elif fx.const_expr(COMPACT_MODE != 0):
            assert GROUP_TILE_M == 16 and GROUP_TILE_N == 16 and THREADS_PER_GROUP == 32 and WAVE_GROUPS_M == 1
            assert (COMPACT_MODE == 1 and m in (1, 2)) or (COMPACT_MODE == 2 and m in (4, 8))
            if fx.const_expr(m == 1):
                if thread_id_in_wave_group < 16:
                    reduce_compact_partials()
            else:
                reduce_compact_partials()
        else:
            # Publish each thread's FP32 slots to the group's distinct split plane.
            tile_values = GROUP_TILE_M * GROUP_TILE_N
            thread_offset = thread_id_in_wave_group * ACCUMULATOR_VALUES
            partial_offset = (
                flat_group_id * SPLIT_K + split_id
            ) * tile_values + thread_offset
            partial_view = fx.make_view(
                fx.get_iter(partials) + partial_offset, c_accum.layout
            )
            copy_128b_f32 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
            fx.copy(copy_128b_f32, c_accum, partial_view)

            # One counter per (output tile, thread), shared by its split-K peers.
            # AcqRel publishes this thread's stores and acquires all earlier arrivals.
            counter_ptr = (
                fx.get_iter(counters)
                + flat_group_id * THREADS_PER_GROUP
                + thread_id_in_wave_group
            )
            arrived = fx.atomic_add(
                counter_ptr,
                1,
                ordering=fx.AtomicOrdering.AcqRel,
                syncscope=fx.rocdl.SyncScope.Agent,
            )
            last_arrival = arrived == SPLIT_K - 1
            finalizer = scf.IfOp(last_arrival.ir_value(), [], has_else=False)
            with ir.InsertionPoint(finalizer.then_block):
                # No polling: only the last thread for these output slots reduces.
                partial_registers = fx.make_fragment_like(c_accum)
                if fx.const_expr(TWO_ACCUMULATOR_REDUCTION):
                    c_accum.fill(0)
                    alternate_accum = fx.make_fragment_like(c_accum)
                    alternate_accum.fill(0)
                    for part in fx.range_constexpr(SPLIT_K):
                        source_offset = (
                            flat_group_id * SPLIT_K + part
                        ) * tile_values + thread_offset
                        partial_source = fx.make_view(
                            fx.get_iter(partials) + source_offset, c_accum.layout
                        )
                        fx.copy(copy_128b_f32, partial_source, partial_registers)
                        if fx.const_expr(part % 2 == 0):
                            for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
                                c_accum[slot] = c_accum[slot] + partial_registers[slot]
                        else:
                            for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
                                alternate_accum[slot] = alternate_accum[slot] + partial_registers[slot]
                    for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
                        c_accum[slot] = c_accum[slot] + alternate_accum[slot]
                elif fx.const_expr(STAGGER_A and SPLIT_K == 2 and ACCUMULATOR_VALUES == 128):
                    # The last arrival still owns its contribution. Read its
                    # peer in physical register order, just as partial_view
                    # stored it. WMMA's logical M and N axes are transposed.
                    flat_c = fx.make_view(fx.get_iter(c_accum), fx.make_layout(128, 1))
                    peer = (flat_group_id * 2 + (1 - split_id)) * tile_values + thread_offset
                    for half in fx.range_constexpr(2):
                        first = half * 64
                        src = fx.make_view(fx.get_iter(partials) + peer + first, fx.make_layout(64, 1))
                        other = fx.make_rmem_tensor(64, fx.Float32)
                        fx.copy(copy_128b_f32, src, other)
                        for slot in fx.range_constexpr(64):
                            flat_c[first + slot] = flat_c[first + slot] + other[slot]
                        # Without an instruction fence LLVM hoists both loads
                        # and spills 16 bytes per lane on gfx1151.
                        fx.rocdl.sched_barrier(0)
                else:
                    c_accum.fill(0)
                    for part in fx.range_constexpr(SPLIT_K):
                        source_offset = (
                            flat_group_id * SPLIT_K + part
                        ) * tile_values + thread_offset
                        partial_source = fx.make_view(
                            fx.get_iter(partials) + source_offset, c_accum.layout
                        )
                        fx.copy(copy_128b_f32, partial_source, partial_registers)
                        for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
                            c_accum[slot] = c_accum[slot] + partial_registers[slot]
                store_output()
                # Same-stream launches can reuse the workspace without a clear kernel.
                fx.generic_store(
                    counter_ptr,
                    fx.Int32(0),
                    memory_order=fx.AtomicOrdering.Release,
                    syncscope=fx.rocdl.SyncScope.Agent,
                )
                scf.yield_([])


@flyc.jit
def _launch_matmul_mxfp4_repacked(
    a: fx.Tensor,
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    c: fx.Tensor,
    partials,
    counters,
    m: fx.Constexpr,
    n: fx.Constexpr,
    k: fx.Constexpr,
    stream: fx.Stream = fx.Stream(None),  # noqa: B008 -- native stream default
    *,
    GROUP_TILE_M: fx.Constexpr,
    GROUP_TILE_N: fx.Constexpr,
    STAGE_K: fx.Constexpr,
    WAVES_M: fx.Constexpr,
    WAVES_N: fx.Constexpr,
    WAVE_GROUPS_M: fx.Constexpr,
    WAVE_GROUPS_N: fx.Constexpr,
    K_UNROLL: fx.Constexpr,
    RIGHT_CACHE_MODIFIER: fx.Constexpr,
    LEFT_CACHE_MODIFIER: fx.Constexpr,
    LEFT_IN_REGISTERS: fx.Constexpr,
    RIGHT_IN_REGISTERS: fx.Constexpr,
    GROUP_M: fx.Constexpr,
    SPLIT_K: fx.Constexpr,
    A_ROW_LAYOUT: fx.Constexpr,
    B_ROW_LAYOUT: fx.Constexpr,
    LDS_BUFFERS: fx.Constexpr,
    SERPENTINE_TRAVERSAL: fx.Constexpr = False,
    TWO_ACCUMULATOR_REDUCTION: fx.Constexpr = False,
    COLUMN_SHIFT_PER_ROW: fx.Constexpr = 0,
    SHARED_LDS_SCALE_TABLE: fx.Constexpr = False,
    COMPACT_MODE: fx.Constexpr = 0,
    FENCE_STAGE_LOADS: fx.Constexpr = False,
    HOIST_B_SCALE_GUARD: fx.Constexpr = False,
    SPLIT_K_IN_WORKGROUP: fx.Constexpr = False,
    RIGHT_CACHE_HOT_STAGES: fx.Constexpr = 0,
    RIGHT_CACHE_PHASE_LENGTH: fx.Constexpr = 4,
    B_DECODE_INTERLEAVE: fx.Constexpr = False,
    COOPERATIVE_DIRECT_B: fx.Constexpr = False,
    LAST_SPLIT_PARTIAL_BYPASS: fx.Constexpr = False,
):
    WAVE_GROUPS = WAVE_GROUPS_M * WAVE_GROUPS_N
    BLOCK_M = GROUP_TILE_M * WAVE_GROUPS_M
    BLOCK_N = GROUP_TILE_N * WAVE_GROUPS_N
    THREADS_PER_GROUP = 32 * WAVES_M * WAVES_N
    THREADS_PER_BLOCK = THREADS_PER_GROUP * WAVE_GROUPS
    rows = _row_extent(a, m)
    _matmul_mxfp4_repacked(
        a,
        b_packed,
        b_scales,
        c,
        partials,
        counters,
        m,
        n,
        k,
        GROUP_TILE_M=GROUP_TILE_M,
        GROUP_TILE_N=GROUP_TILE_N,
        STAGE_K=STAGE_K,
        WAVES_M=WAVES_M,
        WAVES_N=WAVES_N,
        WAVE_GROUPS_M=WAVE_GROUPS_M,
        WAVE_GROUPS_N=WAVE_GROUPS_N,
        K_UNROLL=K_UNROLL,
        RIGHT_CACHE_MODIFIER=RIGHT_CACHE_MODIFIER,
        LEFT_CACHE_MODIFIER=LEFT_CACHE_MODIFIER,
        LEFT_IN_REGISTERS=LEFT_IN_REGISTERS,
        RIGHT_IN_REGISTERS=RIGHT_IN_REGISTERS,
        GROUP_M=GROUP_M,
        SPLIT_K=SPLIT_K,
        A_ROW_LAYOUT=A_ROW_LAYOUT,
        B_ROW_LAYOUT=B_ROW_LAYOUT,
        LDS_BUFFERS=LDS_BUFFERS,
        SERPENTINE_TRAVERSAL=SERPENTINE_TRAVERSAL,
        TWO_ACCUMULATOR_REDUCTION=TWO_ACCUMULATOR_REDUCTION,
        COLUMN_SHIFT_PER_ROW=COLUMN_SHIFT_PER_ROW,
        SHARED_LDS_SCALE_TABLE=SHARED_LDS_SCALE_TABLE,
        COMPACT_MODE=COMPACT_MODE,
        FENCE_STAGE_LOADS=FENCE_STAGE_LOADS,
        HOIST_B_SCALE_GUARD=HOIST_B_SCALE_GUARD,
        SPLIT_K_IN_WORKGROUP=SPLIT_K_IN_WORKGROUP,
        RIGHT_CACHE_HOT_STAGES=RIGHT_CACHE_HOT_STAGES,
        RIGHT_CACHE_PHASE_LENGTH=RIGHT_CACHE_PHASE_LENGTH,
        B_DECODE_INTERLEAVE=B_DECODE_INTERLEAVE,
        COOPERATIVE_DIRECT_B=COOPERATIVE_DIRECT_B,
        LAST_SPLIT_PARTIAL_BYPASS=LAST_SPLIT_PARTIAL_BYPASS,
    ).launch(
        grid=(
            fx.ceildiv(rows, BLOCK_M) * fx.ceildiv(n, BLOCK_N) * (1 if SPLIT_K_IN_WORKGROUP else SPLIT_K),
            1,
            1,
        ),
        block=(THREADS_PER_BLOCK * (SPLIT_K if SPLIT_K_IN_WORKGROUP else 1), 1, 1),
        stream=stream,
    )
