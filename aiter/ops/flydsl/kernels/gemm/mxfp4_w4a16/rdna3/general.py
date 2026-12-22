# SPDX-License-Identifier: MIT

"""General WMMA with register or LDS staging and local or global split-K reduction."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, scf

from .common import (
    MX_BLOCK_K,
    RUNTIME_M,
    _bf16_tables,
    _copy_valid_columns,
    _create_staging_views,
    _decode_bf16_word,
    _decode_edge_word,
    _decode_mxfp4_word,
    _lds_slot,
    _register_bf16_tables,
    _row_extent,
    _runtime_m_output_tile,
    _slot_view,
    _word_coordinates,
    reduce_tiny_m_partials,
)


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
    COLUMN_SHIFT_PER_ROW: fx.Constexpr,
    SHARED_LDS_SCALE_TABLE: fx.Constexpr,
    COMPACT_M_PARTIALS: fx.Constexpr,
    FENCE_STAGE_LOADS: fx.Constexpr,
    HOIST_B_SCALE_GUARD: fx.Constexpr,
    SPLIT_K_IN_WORKGROUP: fx.Constexpr,
    RIGHT_CACHE_HOT_STAGES: fx.Constexpr,
    RIGHT_CACHE_PHASE_LENGTH: fx.Constexpr,
    LAST_SPLIT_PARTIAL_BYPASS: fx.Constexpr,
):
    MMA_M, MMA_N, MMA_K = 16, 16, 16
    BLOCK_N = GROUP_TILE_N * WAVE_GROUPS_N
    THREADS_PER_GROUP = 32 * WAVES_M * WAVES_N
    THREADS_PER_TILE = THREADS_PER_GROUP * WAVE_GROUPS_N
    thread_in_tile = fx.thread_idx.x
    if fx.const_expr(SPLIT_K_IN_WORKGROUP):
        thread_in_tile = thread_in_tile % THREADS_PER_TILE
    group_col = 0 if WAVE_GROUPS_N == 1 else thread_in_tile // THREADS_PER_GROUP
    thread_id_in_wave_group = thread_in_tile % THREADS_PER_GROUP
    B_ROW_PADDING = B_ROW_LAYOUT[2] - STAGE_K
    B_ROWS_ARE_FACTORED = isinstance(B_ROW_LAYOUT[0], tuple)
    lds_address_spaces = ir.ArrayAttr.get(
        [ir.Attribute.parse("#gpu.address_space<workgroup>")]
    )
    barrier_scope = (
        gpu.BarrierScope.Subgroup if WAVE_GROUPS_N > 1 else gpu.BarrierScope.Workgroup
    )

    def lds_barrier():
        if fx.const_expr(not LEFT_IN_REGISTERS or not RIGHT_IN_REGISTERS):
            fx.barrier(address_spaces=lds_address_spaces, scope=barrier_scope)

    a_buffer = fx.rocdl.make_buffer_tensor(a, max_size=False)
    b_packed_buffer = fx.rocdl.make_buffer_tensor(b_packed, max_size=False)
    b_scales_buffer = fx.rocdl.make_buffer_tensor(b_scales, max_size=False)
    c_buffer = fx.rocdl.make_buffer_tensor(c, max_size=False)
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
    if fx.const_expr(HAS_K_TAIL):
        a_coordinates = fx.make_view(
            fx.make_int_tuple((0, 0)), fx.make_identity_layout((rows, k))
        )
        a_coordinate_tiles = fx.flat_divide(a_coordinates, (GROUP_TILE_M, STAGE_K))
    if fx.const_expr(HAS_N_TAIL):
        c_coordinates = fx.make_view(
            fx.make_int_tuple((0, 0)), fx.make_identity_layout((rows, n))
        )
        c_coordinate_tiles = fx.flat_divide(c_coordinates, (GROUP_TILE_M, BLOCK_N))
    c_block_tiles = fx.flat_divide(c_global_view, (GROUP_TILE_M, BLOCK_N))
    blocks_n = fx.size(c_block_tiles.shape[3]).to_py_value()
    if fx.const_expr(SPLIT_K_IN_WORKGROUP):
        output_block_id = fx.block_idx.x
        split_id = fx.thread_idx.x // THREADS_PER_TILE
    else:
        output_block_id = fx.block_idx.x // SPLIT_K
        split_id = fx.block_idx.x % SPLIT_K
    if fx.const_expr(m == RUNTIME_M):
        blocks_m = fx.Int32(fx.ceildiv(rows, GROUP_TILE_M))
        block_row, block_col = _runtime_m_output_tile(
            output_block_id, blocks_m, blocks_n, GROUP_M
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

    if fx.const_expr(COLUMN_SHIFT_PER_ROW != 0):
        block_col = (block_col + block_row * COLUMN_SHIFT_PER_ROW) % blocks_n
    c_block_view = fx.slice(c_block_tiles, (None, None, block_row, block_col))
    c_group_tiles = fx.flat_divide(c_block_view, (GROUP_TILE_M, GROUP_TILE_N))
    c_group_view = fx.slice(c_group_tiles, (None, None, 0, group_col))
    output_group_layout = fx.make_layout(
        (blocks_m, blocks_n * WAVE_GROUPS_N),
        (blocks_n * WAVE_GROUPS_N, 1),
    )
    output_group_col = block_col * WAVE_GROUPS_N + group_col
    flat_group_id = fx.get_scalar(
        fx.crd2idx((block_row, output_group_col), output_group_layout)
    )
    a_block_tiles = fx.flat_divide(a_global_view, (GROUP_TILE_M, STAGE_K))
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
    if fx.const_expr(RIGHT_CACHE_HOT_STAGES):
        b_packed_hot_load = fx.make_copy_atom(fx.rocdl.BufferCopy32b(2), fx.Uint8)
        b_scale_hot_load = fx.make_copy_atom(fx.rocdl.BufferCopy8b(2), fx.Uint8)
    a_block_model = fx.slice(a_block_tiles, (None, None, 0, 0))
    a_group_models = fx.flat_divide(a_block_model, (GROUP_TILE_M, STAGE_K))
    a_group_global_view = fx.slice(a_group_models, (None, None, 0, 0))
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
        WAVE_GROUPS_N,
        group_col,
        A_ROW_LAYOUT,
        B_ROW_LAYOUT,
        LDS_BUFFERS,
        LDS_SPLITS=SPLIT_K if SPLIT_K_IN_WORKGROUP else 1,
        split_id=split_id,
        shared=shared,
    )
    A_SLOT_STRIDE = WAVE_GROUPS_N * GROUP_TILE_M * A_ROW_LAYOUT[2]
    B_SLOT_STRIDE = WAVE_GROUPS_N * GROUP_TILE_N * B_ROW_LAYOUT[2]
    thread_mma = mma.thr_slice(thread_id_in_wave_group)
    c_accum = thread_mma.make_fragment_C(c_group_view)
    ACCUMULATOR_VALUES = fx.size(c_accum.shape).to_py_value()
    c_accum.fill(0)
    staging_value_layout = fx.make_ordered_layout((1, 8), (1, 0))
    a_gmem_load = fx.make_copy_atom(
        fx.rocdl.BufferCopy128b(LEFT_CACHE_MODIFIER), fx.BFloat16
    )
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
        if fx.const_expr(HAS_N_TAIL):
            # A channel past N would otherwise read the next K group's bytes.
            start = (first_channel + local_channel < n).select(
                start, (k // group_k) * n * copy_bytes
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
        if fx.const_expr(hot_b):
            fx.copy(b_packed_hot_load, packed_source, packed_registers)
        else:
            fx.copy(b_packed_load, packed_source, packed_registers)
        word = fx.Uint32(0)
        for byte_slot in fx.range_constexpr(4):
            byte = fx.Uint8(packed_registers[byte_slot]).to(fx.Uint32)
            word = word | (byte << (8 * byte_slot))
        return word

    def load_b_scale(local_channel, first_k, hot_b=False):
        scale_group_view = b_word_tile(
            b_scales_buffer, local_channel, first_k, MX_BLOCK_K, 1
        )
        thread_copy = b_scale_copy.get_slice(local_channel)
        scale_source = thread_copy.partition_S(scale_group_view)
        scale_register = fx.make_fragment_like(scale_source)
        if fx.const_expr(hot_b):
            fx.copy(b_scale_hot_load, scale_source, scale_register)
        else:
            fx.copy(b_scale_load, scale_source, scale_register)
        return fx.Uint8(scale_register[0])

    def prefetch_b_for_registers(stage_first_k):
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
        a_group_view = fx.slice(a_group_tiles, (None, None, 0, 0))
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
                    coordinate_groups, (None, None, 0, 0)
                )
                a_global_destination.fill(0)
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
        if fx.const_expr(RIGHT_IN_REGISTERS):
            publish_b_to_registers()
        else:
            publish_b_to_lds(buffer_slot)
        lds_barrier()

    if fx.const_expr(STAGGER_A):
        a_next = fx.flat_divide(
            a_staging_fragment, (MMA_K, GROUP_TILE_M // (MMA_M * WAVES_M), 1)
        )

        def load_next_a(tile_k, inner_k):
            block = fx.slice(a_block_tiles, (None, None, block_row, tile_k))
            chunks = fx.flat_divide(block, (GROUP_TILE_M, MMA_K))
            chunk = fx.slice(chunks, (None, None, 0, inner_k))
            destination = fx.slice(a_next, (None, None, None, 0, 0, inner_k))
            fx.copy(
                a_gmem_load,
                a_global_thread_copy.partition_S(chunk),
                a_global_thread_copy.retile(destination),
            )

    def compute_stage(buffer_slot, next_tile=None):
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
    load_stage(initial_tile_k, RIGHT_CACHE_HOT_STAGES > 0)
    publish_stage(0)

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
                    coordinate_groups, (None, None, 0, group_col)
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

    if fx.const_expr(LAST_SPLIT_PARTIAL_BYPASS):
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

            for part in fx.range_constexpr(SPLIT_K):
                if part == split_id:
                    for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
                        partial_registers[slot] = own_partial[slot]
                else:
                    loaded = load_partial(part)
                    for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
                        partial_registers[slot] = loaded[slot]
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
    elif fx.const_expr(SPLIT_K_IN_WORKGROUP):
        # Each K partition has the same thread-to-output layout. The first
        # partition already owns its contribution and only reads its peers.
        TILE_VALUES = GROUP_TILE_M * BLOCK_N
        SCRATCH_VALUES = TILE_VALUES * (SPLIT_K - 1)
        scratch = shared.allocate(fx.Array[fx.Float32, SCRATCH_VALUES, 16]).peek()
        data = scratch.view(fx.make_layout(SCRATCH_VALUES, 1))
        thread_offset = thread_in_tile * ACCUMULATOR_VALUES
        copy_partial = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
        if split_id != 0:
            local_offset = (split_id - 1) * TILE_VALUES + thread_offset
            lds_destination = fx.make_view(fx.get_iter(data) + local_offset, c_accum.layout)
            fx.copy(copy_partial, c_accum, lds_destination)
        fx.barrier(address_spaces=lds_address_spaces, scope=gpu.BarrierScope.Workgroup)
        if split_id == 0:
            lds_part = fx.make_fragment_like(c_accum)
            for part in fx.range_constexpr(SPLIT_K - 1):
                source_index = part * TILE_VALUES + thread_offset
                lds_source = fx.make_view(fx.get_iter(data) + source_index, c_accum.layout)
                fx.copy(copy_partial, lds_source, lds_part)
                for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
                    c_accum[slot] = c_accum[slot] + lds_part[slot]
            store_output()
    elif fx.const_expr(SPLIT_K == 1):
        store_output()
    elif fx.const_expr(COMPACT_M_PARTIALS):
        reduce_tiny_m_partials(
            c_accum, partials, counters, flat_group_id, split_id,
            thread_id_in_wave_group, m, GROUP_TILE_N, SPLIT_K, store_output,
        )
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
            if fx.const_expr(STAGGER_A and SPLIT_K == 2 and ACCUMULATOR_VALUES == 128):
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
def launch_mxfp4_w4a16(
    a: fx.Tensor,
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    c: fx.Tensor,
    partials,
    counters,
    m: fx.Constexpr,
    n: fx.Constexpr,
    k: fx.Constexpr,
    GROUP_TILE_M: fx.Constexpr,
    GROUP_TILE_N: fx.Constexpr,
    STAGE_K: fx.Constexpr,
    WAVES_M: fx.Constexpr,
    WAVES_N: fx.Constexpr,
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
    COLUMN_SHIFT_PER_ROW: fx.Constexpr,
    SHARED_LDS_SCALE_TABLE: fx.Constexpr,
    COMPACT_M_PARTIALS: fx.Constexpr,
    FENCE_STAGE_LOADS: fx.Constexpr,
    HOIST_B_SCALE_GUARD: fx.Constexpr,
    SPLIT_K_IN_WORKGROUP: fx.Constexpr,
    RIGHT_CACHE_HOT_STAGES: fx.Constexpr,
    RIGHT_CACHE_PHASE_LENGTH: fx.Constexpr,
    LAST_SPLIT_PARTIAL_BYPASS: fx.Constexpr,
    stream: fx.Stream,
):
    BLOCK_N = GROUP_TILE_N * WAVE_GROUPS_N
    THREADS_PER_GROUP = 32 * WAVES_M * WAVES_N
    THREADS_PER_BLOCK = THREADS_PER_GROUP * WAVE_GROUPS_N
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
        COLUMN_SHIFT_PER_ROW=COLUMN_SHIFT_PER_ROW,
        SHARED_LDS_SCALE_TABLE=SHARED_LDS_SCALE_TABLE,
        COMPACT_M_PARTIALS=COMPACT_M_PARTIALS,
        FENCE_STAGE_LOADS=FENCE_STAGE_LOADS,
        HOIST_B_SCALE_GUARD=HOIST_B_SCALE_GUARD,
        SPLIT_K_IN_WORKGROUP=SPLIT_K_IN_WORKGROUP,
        RIGHT_CACHE_HOT_STAGES=RIGHT_CACHE_HOT_STAGES,
        RIGHT_CACHE_PHASE_LENGTH=RIGHT_CACHE_PHASE_LENGTH,
        LAST_SPLIT_PARTIAL_BYPASS=LAST_SPLIT_PARTIAL_BYPASS,
    ).launch(
        grid=(
            fx.ceildiv(rows, GROUP_TILE_M) * fx.ceildiv(n, BLOCK_N) * (1 if SPLIT_K_IN_WORKGROUP else SPLIT_K),
            1,
            1,
        ),
        block=(THREADS_PER_BLOCK * (SPLIT_K if SPLIT_K_IN_WORKGROUP else 1), 1, 1),
        stream=stream,
    )
