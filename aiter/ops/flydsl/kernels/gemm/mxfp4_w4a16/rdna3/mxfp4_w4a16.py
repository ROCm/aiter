# SPDX-License-Identifier: MIT

"""AITER dispatch and MXFP4 compatibility for RDNA3.5."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm, scf

from .common import (
    MX_BLOCK_K,
    RUNTIME_M,
    _copy_tail_segments,
    _copy_valid_columns,
    _create_staging_views,
    _lds_slot,
    _row_extent,
    _runtime_m_output_tile,
    _slot_view,
    _tail_segments,
    _word_coordinates,
)
from .pipeline import _launch_matmul_mxfp4_repacked as _launch_pipeline
from .repacked import _launch_matmul_mxfp4_repacked
from .scale_reuse4_repacked import _launch_matmul_mxfp4_repacked as _launch_compact


def _decode_mxfp4_word(b_packed_word, scale_byte):
    """Decode eight consecutive K weights using their shared E8M0 scale."""
    # The eight little-endian byte entries are twice the E2M1 magnitudes.
    # Each perm_b32 looks up the four even or four odd nibbles in parallel.
    low, high = fx.Uint32(0x03020100), fx.Uint32(0x0C080604)
    even_codes = b_packed_word & 0x07070707
    odd_codes = (b_packed_word >> 4) & 0x07070707
    even_magnitudes = fx.Uint32(fx.rocdl.perm_b32(high, low, even_codes))
    odd_magnitudes = fx.Uint32(fx.rocdl.perm_b32(high, low, odd_codes))

    values = []
    for value_id in range(8):
        magnitudes = even_magnitudes if value_id % 2 == 0 else odd_magnitudes
        doubled_magnitude = (magnitudes >> (8 * (value_id // 2))) & 255
        # Subtracting 128 applies the E8M0 scale and cancels the table's factor of two.
        value = doubled_magnitude.to(fx.Int32).to(fx.Float32)
        power = scale_byte - 128
        scaled = fx.Float32(
            llvm.intr_ldexp(fx.Float32.ir_type, value.ir_value(), power.ir_value())
        )
        # Take the BF16 bits and restore the sign from the original nibble.
        code = (b_packed_word >> (value_id * 4)) & 15
        bits = (scaled.bitcast(fx.Uint32) >> 16) | ((code & 8) << 12)
        bits = (scale_byte == 255).select(fx.Uint32(0x7FC0), bits)
        values.append(bits.to(fx.Uint16).bitcast(fx.BFloat16))
    return tuple(values)


@flyc.kernel
def _mxfp4_w4a16_compat(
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
    LEGACY_PACKED: fx.Constexpr,
    COLUMN_SHIFT_PER_ROW: fx.Constexpr = 0,
    FENCE_STAGE_LOADS: fx.Constexpr = False,
):
    MMA_M, MMA_N, MMA_K = 16, 16, 16
    WAVE_GROUPS = WAVE_GROUPS_M * WAVE_GROUPS_N
    BLOCK_M = GROUP_TILE_M * WAVE_GROUPS_M
    BLOCK_N = GROUP_TILE_N * WAVE_GROUPS_N
    THREADS_PER_GROUP = 32 * WAVES_M * WAVES_N
    wave_group = fx.thread_idx.x // THREADS_PER_GROUP
    thread_id_in_wave_group = fx.thread_idx.x % THREADS_PER_GROUP
    B_ROW_PADDING = B_ROW_LAYOUT[2] - STAGE_K
    B_ROWS_ARE_FACTORED = isinstance(B_ROW_LAYOUT[0], tuple)
    lds_address_spaces = ir.ArrayAttr.get(
        [ir.Attribute.parse("#gpu.address_space<workgroup>")]
    )
    barrier_scope = (
        gpu.BarrierScope.Subgroup if WAVE_GROUPS > 1 else gpu.BarrierScope.Workgroup
    )

    def lds_barrier():
        # LDS-only ordering; global split-K publication keeps its agent atomics.
        if fx.const_expr(not LEFT_IN_REGISTERS or not RIGHT_IN_REGISTERS):
            fx.barrier(address_spaces=lds_address_spaces, scope=barrier_scope)

    # Bound each buffer by the size of its incoming tensor.
    a_buffer = fx.rocdl.make_buffer_tensor(a, max_size=False)
    # The incoming contiguous tensors are [ceil(K/8), N, 4] and [ceil(K/32), N].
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
    # Coordinate views are needed only where a contiguous axis can cross rows.
    LEFT_TAIL_SEGMENTS = _tail_segments(k)
    REAL_K_STAGES = fx.ceildiv(k, STAGE_K).value
    HAS_EMPTY_K_STAGES = REAL_K_STAGES % SPLIT_K != 0
    HAS_K_TAIL = k % STAGE_K != 0
    HAS_N_TAIL = n % BLOCK_N != 0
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
    # Decode block traversal separately from groups inside the block.
    group_layout = fx.make_layout((WAVE_GROUPS_M, WAVE_GROUPS_N), (WAVE_GROUPS_N, 1))
    group_coords = fx.idx2crd(wave_group, group_layout)
    group_row = fx.get_scalar(group_coords[0])
    group_col = fx.get_scalar(group_coords[1])

    c_block_tiles = fx.flat_divide(c_global_view, (BLOCK_M, BLOCK_N))
    blocks_n = fx.size(c_block_tiles.shape[3]).to_py_value()
    output_block_id = fx.block_idx.x // SPLIT_K
    split_id = fx.block_idx.x % SPLIT_K
    if fx.const_expr(m == RUNTIME_M):
        blocks_m = fx.Int32(fx.ceildiv(rows, BLOCK_M))
        block_row, block_col = _runtime_m_output_tile(output_block_id, blocks_m, blocks_n, GROUP_M)
    else:
        blocks_m = fx.size(c_block_tiles.shape[2]).to_py_value()
        group_m_width = min(GROUP_M, blocks_m)
        full_m_groups, tail_rows = divmod(blocks_m, group_m_width)
        full_rows = full_m_groups * group_m_width
        full_tile_count = full_rows * blocks_n

        # The last traversal group can contain fewer M tiles.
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

    if fx.const_expr(COLUMN_SHIFT_PER_ROW != 0):
        block_col = (block_col + block_row * COLUMN_SHIFT_PER_ROW) % blocks_n

    # Select the complete block output, then this group's output tile.
    c_block_view = fx.slice(c_block_tiles, (None, None, block_row, block_col))
    c_group_tiles = fx.flat_divide(c_block_view, (GROUP_TILE_M, GROUP_TILE_N))
    c_group_view = fx.slice(c_group_tiles, (None, None, group_row, group_col))

    # Workspace IDs name group output tiles independently of launch order.
    output_group_layout = fx.make_layout(
        (blocks_m * WAVE_GROUPS_M, blocks_n * WAVE_GROUPS_N),
        (blocks_n * WAVE_GROUPS_N, 1),
    )
    output_group_row = block_row * WAVE_GROUPS_M + group_row
    output_group_col = block_col * WAVE_GROUPS_N + group_col
    flat_group_id = fx.get_scalar(
        fx.crd2idx((output_group_row, output_group_col), output_group_layout)
    )

    # A block tiles cover the output rows for one K stage.
    a_block_tiles = fx.flat_divide(a_global_view, (BLOCK_M, STAGE_K))

    mma_atom = fx.make_mma_atom(
        fx.rocdl.WMMA(MMA_M, MMA_N, MMA_K, fx.BFloat16, fx.Float32)
    )
    mma = fx.make_tiled_mma(
        mma_atom, fx.make_layout((WAVES_M, WAVES_N, 1), (1, WAVES_M, 0))
    )
    copy_128b = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
    copy_16b = fx.make_copy_atom(fx.UniversalCopy16b(), fx.BFloat16)

    # At a given K position each copy slot selects one channel's word or scale.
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

    # The first global A tile supplies the full-stage shape (GROUP_TILE_M, STAGE_K).
    # load_stage selects the actual source using block_row, group_row, and tile_k.
    a_block_model = fx.slice(a_block_tiles, (None, None, 0, 0))
    a_group_models = fx.flat_divide(a_block_model, (GROUP_TILE_M, STAGE_K))
    a_group_global_view = fx.slice(a_group_models, (None, None, 0, 0))

    # Direct A uses the global shape model and skips LDS allocation for A.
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
    )
    A_SLOT_STRIDE = WAVE_GROUPS * GROUP_TILE_M * A_ROW_LAYOUT[2]
    B_SLOT_STRIDE = WAVE_GROUPS * GROUP_TILE_N * B_ROW_LAYOUT[2]

    thread_mma = mma.thr_slice(thread_id_in_wave_group)
    c_accum = thread_mma.make_fragment_C(c_group_view)
    ACCUMULATOR_VALUES = fx.size(c_accum.shape).to_py_value()
    c_accum.fill(0)

    # Staging copies for A and B.
    staging_value_layout = fx.make_ordered_layout((1, 8), (1, 0))
    a_gmem_load = fx.make_copy_atom(
        fx.rocdl.BufferCopy128b(LEFT_CACHE_MODIFIER), fx.BFloat16
    )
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
        else:
            return fx.make_tiled_copy(
                atom, a_staging_copy_tv, a_staging_copy_tile
            ).get_slice(thread_id_in_wave_group)

    a_global_thread_copy = make_a_global_copy(a_gmem_load)
    a_global_destination = a_global_thread_copy.retile(a_staging_fragment)

    # In register mode each lane loads its own WMMA column. For LDS, lanes
    # cooperatively load neighboring channels' words from the same K position.
    WORDS_PER_CHANNEL = STAGE_K // 8
    if fx.const_expr(RIGHT_IN_REGISTERS):
        B_COLUMNS_PER_THREAD = GROUP_TILE_N // (MMA_N * WAVES_N)
        WORDS_PER_THREAD = B_COLUMNS_PER_THREAD * WORDS_PER_CHANNEL
        wave_n = (thread_id_in_wave_group // 32) // WAVES_M
        b_lane_channel = wave_n * MMA_N + thread_id_in_wave_group % MMA_N
    else:
        WORDS_PER_THREAD = GROUP_TILE_N * WORDS_PER_CHANNEL // THREADS_PER_GROUP
        if fx.const_expr(B_ROWS_ARE_FACTORED):
            b_lds_words = fx.flat_divide(b_group_staging_view, (GROUP_TILE_N, 8))
    b_packed_staging_fragment = fx.make_rmem_tensor(WORDS_PER_THREAD, fx.Uint32)
    b_scale_staging_fragment = fx.make_rmem_tensor(WORDS_PER_THREAD, fx.Uint8)

    def b_word_coordinates(slot):
        if fx.const_expr(RIGHT_IN_REGISTERS):
            column_slot = slot // WORDS_PER_CHANNEL
            return (
                b_lane_channel + column_slot * MMA_N * WAVES_N,
                slot % WORDS_PER_CHANNEL,
            )
        else:
            word = slot * THREADS_PER_GROUP + thread_id_in_wave_group
            return _word_coordinates(word, GROUP_TILE_N)

    lds_read = copy_128b if STAGE_K == 32 else copy_16b
    # MMA copies for A and B.
    a_group_staging_tiled = fx.flat_divide(a_group_staging_view, (GROUP_TILE_M, MMA_K))
    a_group_staging_mma_initial_view = fx.slice(
        a_group_staging_tiled, (None, None, 0, 0)
    )
    # WMMA consumes one MMA_K step at a time.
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
        b_group_model = fx.make_view(
            fx.get_iter(a_group_staging_view),
            fx.make_layout((GROUP_TILE_N, STAGE_K), (STAGE_K, 1)),
        )
        b_stage_model = fx.flat_divide(b_group_model, (GROUP_TILE_N, MMA_K))
        b_r_tile = thread_mma.make_fragment_B(
            fx.slice(b_stage_model, (None, None, 0, 0))
        )
        b_r_destination = b_r_tile
        b_compute_fragment = thread_mma.make_fragment_B(b_group_model)
        b_compute_tiled = fx.flat_divide(
            b_compute_fragment, (MMA_K, B_COLUMNS_PER_THREAD, 1)
        )
    else:
        b_group_staging_tiled = fx.flat_divide(
            b_group_staging_view, (GROUP_TILE_N, MMA_K)
        )
        b_group_staging_initial_view = fx.slice(
            b_group_staging_tiled, (None, None, 0, 0)
        )
        b_lds2reg_thread_copy = fx.make_tiled_copy_B(lds_read, mma).get_slice(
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
                start, fx.ceildiv(k, group_k).value * n * copy_bytes
            )
        return fx.make_view(
            fx.get_iter(buffer) + start,
            fx.make_layout((GROUP_TILE_N, copy_bytes), (copy_bytes, 1)),
        )

    def load_legacy_packed_word(local_channel, first_k):
        # Flat channel-packed prepared weights from the earlier API revision.
        channel = output_group_col * GROUP_TILE_N + local_channel
        word = fx.Uint32(0)
        byte_register = fx.make_rmem_tensor(1, fx.Uint8)
        for value_id in fx.range_constexpr(8):
            row = first_k + value_id
            position = row * n + channel
            byte_offset = position // 2
            if fx.const_expr(HAS_K_TAIL or HAS_N_TAIL):
                valid = (row < k) & (channel < n)
                byte_offset = valid.select(byte_offset, (n * k + 1) // 2)
            byte_view = fx.make_view(
                fx.get_iter(b_packed_buffer) + byte_offset, fx.make_layout(1, 1)
            )
            fx.copy(b_scale_load, byte_view, byte_register)
            byte = fx.Uint8(byte_register[0]).to(fx.Uint32)
            nibble = (byte >> ((position % 2) * 4)) & 15
            word = word | (nibble << (value_id * 4))
        return word

    def load_b_packed_word(local_channel, first_k):
        packed_group_view = b_word_tile(b_packed_buffer, local_channel, first_k, 8, 4)
        thread_copy = b_packed_copy.get_slice(local_channel)
        packed_source = thread_copy.partition_S(packed_group_view)
        packed_registers = fx.make_fragment_like(packed_source)
        fx.copy(b_packed_load, packed_source, packed_registers)
        # Assemble the four copied bytes in the same order as the standalone LUT.
        word = fx.Uint32(0)
        for byte_slot in fx.range_constexpr(4):
            byte = fx.Uint8(packed_registers[byte_slot]).to(fx.Uint32)
            word = word | (byte << (8 * byte_slot))
        return word

    def load_b_scale(local_channel, first_k):
        scale_group_view = b_word_tile(
            b_scales_buffer, local_channel, first_k, MX_BLOCK_K, 1
        )
        thread_copy = b_scale_copy.get_slice(local_channel)
        scale_source = thread_copy.partition_S(scale_group_view)
        scale_register = fx.make_fragment_like(scale_source)
        fx.copy(b_scale_load, scale_source, scale_register)
        return fx.Uint8(scale_register[0])

    def prefetch_b(stage_first_k):
        for slot in fx.range_constexpr(WORDS_PER_THREAD):
            local_channel, word_in_row = b_word_coordinates(slot)
            first_k = stage_first_k + word_in_row * 8
            if fx.const_expr(LEGACY_PACKED):
                packed = load_legacy_packed_word(local_channel, first_k)
            else:
                packed = load_b_packed_word(local_channel, first_k)
            b_packed_staging_fragment[slot] = packed
            b_scale_staging_fragment[slot] = load_b_scale(local_channel, first_k)

    def load_nonempty_stage(tile_k):
        a_block_view = fx.slice(a_block_tiles, (None, None, block_row, tile_k))
        a_group_tiles = fx.flat_divide(a_block_view, (GROUP_TILE_M, STAGE_K))
        a_group_view = fx.slice(a_group_tiles, (None, None, group_row, 0))
        a_source = a_global_thread_copy.partition_S(a_group_view)

        stage_first_k = tile_k * STAGE_K
        prefetch_b(stage_first_k)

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

    def load_stage(tile_k):
        if fx.const_expr(HAS_EMPTY_K_STAGES):
            # Check the stage before slicing. A singleton K-stage stride can be zero.
            stage_exists = tile_k < REAL_K_STAGES
            a_global_destination.fill(0)
            b_packed_staging_fragment.fill(0)
            b_scale_staging_fragment.fill(0)
            if stage_exists:
                load_nonempty_stage(tile_k)
        else:
            load_nonempty_stage(tile_k)

    def b_stage_word_view(row, word_in_row):
        if fx.const_expr(B_ROWS_ARE_FACTORED):
            return fx.slice(b_lds_words, (row, None, 0, word_in_row))
        offset = row * (STAGE_K + B_ROW_PADDING) + word_in_row * 8
        return fx.make_view(
            fx.get_iter(b_group_staging_view) + offset, fx.make_layout(8, 1)
        )

    def publish_b(buffer_slot):
        for slot in fx.range_constexpr(WORDS_PER_THREAD):
            b_packed_word = fx.Uint32(b_packed_staging_fragment[slot])
            scale_byte = fx.Uint8(b_scale_staging_fragment[slot]).to(fx.Int32)
            values = _decode_mxfp4_word(b_packed_word, scale_byte)
            if fx.const_expr(RIGHT_IN_REGISTERS):
                column_slot, word_in_row = divmod(slot, WORDS_PER_CHANNEL)
                for value_id in fx.range_constexpr(8):
                    local_k = word_in_row * 8 + value_id
                    b_compute_fragment[
                        (local_k % MMA_K, column_slot, local_k // MMA_K)
                    ] = values[value_id]
            else:
                row, word_in_row = b_word_coordinates(slot)
                b_decoded_fragment = fx.make_rmem_tensor(8, fx.BFloat16)
                for value_id in fx.range_constexpr(8):
                    b_decoded_fragment[value_id] = values[value_id]
                b_lds_destination = _slot_view(
                    b_stage_word_view(row, word_in_row), buffer_slot, B_SLOT_STRIDE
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
        publish_b(buffer_slot)
        lds_barrier()

    def compute_stage(buffer_slot):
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

    # Prime one stage, then prefetch the next stage before consuming the current one.
    # Equal ceiling-counted slots cover K once. Surplus stages load zeros.
    tiles_per_split = fx.ceildiv(k, STAGE_K * SPLIT_K).value
    initial_tile_k = split_id * tiles_per_split
    load_stage(initial_tile_k)
    publish_stage(0)

    def advance(relative_tile, slot_tile):
        load_stage(initial_tile_k + relative_tile)
        if fx.const_expr(FENCE_STAGE_LOADS):
            # Keep the next stage's loads ahead of the WMMA operand reads.
            fx.rocdl.sched_barrier(0)
        compute_stage(_lds_slot(slot_tile - 1, LDS_BUFFERS))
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
                advance(relative_tile, step + 1)
            else:
                advance(relative_tile, relative_tile)
    for tail in fx.range_constexpr(tail_stages):
        relative_tile = full_groups * K_UNROLL + tail + 1
        advance(relative_tile, relative_tile)

    # Drain the last published stage.
    compute_stage(_lds_slot(last_tile, LDS_BUFFERS))
    lds_barrier()

    def store_output():
        c_registers = fx.make_rmem_tensor(c_accum.layout, fx.BFloat16)
        for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
            c_registers[slot] = c_accum[slot].to(fx.BFloat16)
        # The MMA C plan stores into this group's selected output view.
        gmem_store_16b = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), fx.BFloat16)
        reg2gmem_copy_plan = fx.make_tiled_copy_C(gmem_store_16b, mma)
        reg2gmem_thread_copy = reg2gmem_copy_plan.get_slice(thread_id_in_wave_group)
        reg2gmem_source = reg2gmem_thread_copy.retile(c_registers)
        reg2gmem_dest = reg2gmem_thread_copy.partition_D(c_group_view)
        # Complete groups store through C's descriptor, which also handles M tails.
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
    LEGACY_PACKED: fx.Constexpr,
    SPLIT_NIBBLES: fx.Constexpr,
    stream: fx.Stream,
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
    if fx.const_expr(SPLIT_NIBBLES):
        _launch_matmul_mxfp4_repacked(
            a,
            b_packed,
            b_scales,
            c,
            partials,
            counters,
            m,
            n,
            k,
            stream=stream,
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
        )
    else:
        WAVE_GROUPS = WAVE_GROUPS_M * WAVE_GROUPS_N
        BLOCK_M = GROUP_TILE_M * WAVE_GROUPS_M
        BLOCK_N = GROUP_TILE_N * WAVE_GROUPS_N
        THREADS_PER_GROUP = 32 * WAVES_M * WAVES_N
        THREADS_PER_BLOCK = THREADS_PER_GROUP * WAVE_GROUPS
        rows = _row_extent(a, m)
        _mxfp4_w4a16_compat(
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
            LEGACY_PACKED=LEGACY_PACKED,
            COLUMN_SHIFT_PER_ROW=COLUMN_SHIFT_PER_ROW,
            FENCE_STAGE_LOADS=FENCE_STAGE_LOADS,
            GROUP_M=GROUP_M,
            SPLIT_K=SPLIT_K,
            A_ROW_LAYOUT=A_ROW_LAYOUT,
            B_ROW_LAYOUT=B_ROW_LAYOUT,
            LDS_BUFFERS=LDS_BUFFERS,
        ).launch(
            grid=(
                fx.ceildiv(rows, BLOCK_M) * fx.ceildiv(n, BLOCK_N) * SPLIT_K,
                1,
                1,
            ),
            block=(THREADS_PER_BLOCK, 1, 1),
            stream=stream,
        )


@flyc.jit
def launch_pipeline(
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
    LEGACY_PACKED: fx.Constexpr,
    SPLIT_NIBBLES: fx.Constexpr,
    stream: fx.Stream,
    SERPENTINE_TRAVERSAL: fx.Constexpr,
    TWO_ACCUMULATOR_REDUCTION: fx.Constexpr,
    B_DECODE_PREFETCH: fx.Constexpr,
    B_DECODE_SCALE_REUSE: fx.Constexpr,
    B_CHANNEL_OWNER: fx.Constexpr,
    UPPER_OWNER: fx.Constexpr,
    B_CHANNEL_OWNER_HOIST_SCALE_GUARD: fx.Constexpr,
    FRAGMENT_MAJOR_LDS: fx.Constexpr,
    WMMA_A_CHUNK: fx.Constexpr,
    WMMA_A_PIPELINE: fx.Constexpr,
    XOR_LDS: fx.Constexpr,
):
    _launch_pipeline(
        a,
        b_packed,
        b_scales,
        c,
        partials,
        counters,
        m,
        n,
        k,
        stream=stream,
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
        B_DECODE_PREFETCH=B_DECODE_PREFETCH,
        B_DECODE_SCALE_REUSE=B_DECODE_SCALE_REUSE,
        B_CHANNEL_OWNER=B_CHANNEL_OWNER,
        UPPER_OWNER=UPPER_OWNER,
        B_CHANNEL_OWNER_HOIST_SCALE_GUARD=B_CHANNEL_OWNER_HOIST_SCALE_GUARD,
        FRAGMENT_MAJOR_LDS=FRAGMENT_MAJOR_LDS,
        WMMA_A_CHUNK=WMMA_A_CHUNK,
        WMMA_A_PIPELINE=WMMA_A_PIPELINE,
        XOR_LDS=XOR_LDS,
    )



@flyc.jit
def launch_compact(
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
    LEGACY_PACKED: fx.Constexpr,
    SPLIT_NIBBLES: fx.Constexpr,
    stream: fx.Stream,
    SERPENTINE_TRAVERSAL: fx.Constexpr,
    TWO_ACCUMULATOR_REDUCTION: fx.Constexpr,
    B_DECODE_PREFETCH: fx.Constexpr,
    B_SCALE_REUSE4: fx.Constexpr,
    COMPACT_M_PARTIALS: fx.Constexpr,
    GROUPED_WORDS: fx.Constexpr,
    HOIST_B_SCALE_GUARD: fx.Constexpr,
    FENCE_STAGE_LOADS: fx.Constexpr,
):
    _launch_compact(
        a,
        b_packed,
        b_scales,
        c,
        partials,
        counters,
        m,
        n,
        k,
        stream=stream,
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
        B_DECODE_PREFETCH=B_DECODE_PREFETCH,
        B_SCALE_REUSE4=B_SCALE_REUSE4,
        COMPACT_M_PARTIALS=COMPACT_M_PARTIALS,
        GROUPED_WORDS=GROUPED_WORDS,
        HOIST_B_SCALE_GUARD=HOIST_B_SCALE_GUARD,
        FENCE_STAGE_LOADS=FENCE_STAGE_LOADS,
    )
