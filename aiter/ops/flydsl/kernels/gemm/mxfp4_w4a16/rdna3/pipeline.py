# SPDX-License-Identifier: MIT

"""Prefetched WMMA with configurable scale reuse and wave ownership."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, scf

from .common import (
    MX_BLOCK_K,
    RUNTIME_M,
    _bf16_tables,
    _copy_valid_columns,
    _create_staging_views_linear,
    _decode_bf16_word,
    _decode_edge_word,
    _decode_mxfp4_word,
    _decode_mxfp4_word_with_tables,
    _lds_slot,
    _register_bf16_tables,
    _row_extent,
    _runtime_m_output_tile,
    _slot_view,
    _word_coordinates,
)


def _create_staging_views(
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
    FRAGMENT_MAJOR_LDS,
):
    WAVE_GROUPS = WAVE_GROUPS_M * WAVE_GROUPS_N
    A_LDS_STRIDE, B_LDS_STRIDE = A_ROW_LAYOUT[2], B_ROW_LAYOUT[2]

    @fx.struct
    class BSharedStorage:
        b: fx.Array[
            fx.BFloat16, LDS_BUFFERS * WAVE_GROUPS * B_LDS_STRIDE * GROUP_TILE_N, 16
        ]

    @fx.struct
    class BothSharedStorage:
        a: fx.Array[
            fx.BFloat16, LDS_BUFFERS * WAVE_GROUPS * GROUP_TILE_M * A_LDS_STRIDE, 16
        ]
        b: fx.Array[
            fx.BFloat16, LDS_BUFFERS * WAVE_GROUPS * B_LDS_STRIDE * GROUP_TILE_N, 16
        ]

    @fx.struct
    class ASharedStorage:
        a: fx.Array[
            fx.BFloat16, LDS_BUFFERS * WAVE_GROUPS * GROUP_TILE_M * A_LDS_STRIDE, 16
        ]

    if fx.const_expr(not LEFT_IN_REGISTERS and not RIGHT_IN_REGISTERS):
        lds = fx.SharedAllocator().allocate(BothSharedStorage).peek()
    elif fx.const_expr(not LEFT_IN_REGISTERS):
        lds = fx.SharedAllocator().allocate(ASharedStorage).peek()
    elif fx.const_expr(not RIGHT_IN_REGISTERS):
        lds = fx.SharedAllocator().allocate(BSharedStorage).peek()

    def operand_view(storage, rows, row_layout, fragment_major):
        row_shape, row_strides, row_stride = row_layout
        group_size = rows * row_stride
        if fx.const_expr(fragment_major):
            # Keep each eight-BF16 vector contiguous across producer and WMMA copies.
            layout = fx.make_layout(
                (WAVE_GROUPS_M, WAVE_GROUPS_N, rows, (8, STAGE_K // 8)),
                (WAVE_GROUPS_N * group_size, group_size, 8, (1, rows * 8)),
            )
        else:
            layout = fx.make_layout(
                (WAVE_GROUPS_M, WAVE_GROUPS_N, row_shape, STAGE_K),
                (WAVE_GROUPS_N * group_size, group_size, row_strides, 1),
            )
        tiles = storage.view(layout)
        return fx.slice(tiles, (group_row, group_col, None, None))

    a_group_staging_view = a_group_global_view
    if fx.const_expr(not LEFT_IN_REGISTERS):
        a_group_staging_view = operand_view(
            lds.a, GROUP_TILE_M, A_ROW_LAYOUT, FRAGMENT_MAJOR_LDS in ("a", "both")
        )
    b_group_staging_view = None
    if fx.const_expr(not RIGHT_IN_REGISTERS):
        b_group_staging_view = operand_view(
            lds.b, GROUP_TILE_N, B_ROW_LAYOUT, FRAGMENT_MAJOR_LDS in ("b", "both")
        )
    return a_group_staging_view, b_group_staging_view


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
    B_DECODE_PREFETCH: fx.Constexpr = False,
    B_DECODE_SCALE_REUSE: fx.Constexpr = False,
    FRAGMENT_MAJOR_LDS: fx.Constexpr = "",
    WMMA_A_CHUNK: fx.Constexpr = 0,
    WMMA_A_PIPELINE: fx.Constexpr = False,
    XOR_LDS: fx.Constexpr = "",
    UPPER_OWNER: fx.Constexpr = False,
    B_CHANNEL_OWNER: fx.Constexpr = False,
    B_CHANNEL_OWNER_HOIST_SCALE_GUARD: fx.Constexpr = False,
):
    MMA_M, MMA_N, MMA_K = 16, 16, 16
    if fx.const_expr(not B_CHANNEL_OWNER):
        if fx.const_expr(B_DECODE_SCALE_REUSE):
            ROWS_PER_WAVE = GROUP_TILE_M // (MMA_M * WAVES_M)
            A_CHUNK = WMMA_A_CHUNK if WMMA_A_CHUNK and ROWS_PER_WAVE % WMMA_A_CHUNK == 0 else 0
            PREFETCH_A = WMMA_A_PIPELINE and 0 < A_CHUNK < ROWS_PER_WAVE
    WAVE_GROUPS = WAVE_GROUPS_M * WAVE_GROUPS_N
    BLOCK_M = GROUP_TILE_M * WAVE_GROUPS_M
    BLOCK_N = GROUP_TILE_N * WAVE_GROUPS_N
    THREADS_PER_GROUP = 32 * WAVES_M * WAVES_N
    wave_group = fx.thread_idx.x // THREADS_PER_GROUP
    thread_id_in_wave_group = fx.thread_idx.x % THREADS_PER_GROUP
    B_ROW_PADDING = B_ROW_LAYOUT[2] - STAGE_K
    if fx.const_expr(B_CHANNEL_OWNER):
        B_ROWS_ARE_FACTORED = isinstance(B_ROW_LAYOUT[0], tuple)
    else:
        if fx.const_expr(not B_DECODE_SCALE_REUSE):
            B_ROWS_ARE_FACTORED = isinstance(B_ROW_LAYOUT[0], tuple)
        else:
            B_LDS_FACTORED = isinstance(B_ROW_LAYOUT[0], tuple) or FRAGMENT_MAJOR_LDS in ("b", "both")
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
    if fx.const_expr(B_CHANNEL_OWNER):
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
    REAL_K_STAGES = fx.ceildiv(k, STAGE_K).value
    HAS_EMPTY_K_STAGES = REAL_K_STAGES % SPLIT_K != 0
    HAS_K_TAIL = k % STAGE_K != 0
    HAS_N_TAIL = n % BLOCK_N != 0
    if fx.const_expr(B_CHANNEL_OWNER):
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
    group_layout = fx.make_layout((WAVE_GROUPS_M, WAVE_GROUPS_N), (WAVE_GROUPS_N, 1))
    group_coords = fx.idx2crd(wave_group, group_layout)
    group_row = fx.get_scalar(group_coords[0])
    group_col = fx.get_scalar(group_coords[1])
    c_block_tiles = fx.flat_divide(c_global_view, (BLOCK_M, BLOCK_N))
    if fx.const_expr(B_CHANNEL_OWNER):
        blocks_m = fx.size(c_block_tiles.shape[2]).to_py_value()
    blocks_n = fx.size(c_block_tiles.shape[3]).to_py_value()
    if fx.const_expr(B_CHANNEL_OWNER):
        group_m_width = min(GROUP_M, blocks_m)
    output_block_id = fx.block_idx.x // SPLIT_K
    split_id = fx.block_idx.x % SPLIT_K
    if fx.const_expr(B_CHANNEL_OWNER):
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
    a_block_model = fx.slice(a_block_tiles, (None, None, 0, 0))
    a_group_models = fx.flat_divide(a_block_model, (GROUP_TILE_M, STAGE_K))
    a_group_global_view = fx.slice(a_group_models, (None, None, 0, 0))
    if fx.const_expr(B_CHANNEL_OWNER):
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
        if fx.const_expr(not B_DECODE_SCALE_REUSE):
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
                FRAGMENT_MAJOR_LDS,
            )
    if fx.const_expr(XOR_LDS != ""):
        # A K64 row has eight 16-byte vectors. XOR the row's low three
        # bits into the vector index, keeping each eight-BF16 copy aligned.
        swizzle = fx.static(fx.SwizzleType.get(3, 3, 3))
        if fx.const_expr(XOR_LDS == "a"):
            layout = fx.make_composed_layout(swizzle, 0, a_group_staging_view.layout)
            a_group_staging_view = fx.make_view(fx.get_iter(a_group_staging_view), layout)
        else:
            layout = fx.make_composed_layout(swizzle, 0, b_group_staging_view.layout)
            b_group_staging_view = fx.make_view(fx.get_iter(b_group_staging_view), layout)
    A_SLOT_STRIDE = WAVE_GROUPS * GROUP_TILE_M * A_ROW_LAYOUT[2]
    B_SLOT_STRIDE = WAVE_GROUPS * GROUP_TILE_N * B_ROW_LAYOUT[2]
    thread_mma = mma.thr_slice(thread_id_in_wave_group)
    c_accum = thread_mma.make_fragment_C(c_group_view)
    ACCUMULATOR_VALUES = fx.size(c_accum.shape).to_py_value()
    c_accum.fill(0)
    if fx.const_expr(not B_CHANNEL_OWNER):
        if fx.const_expr(B_DECODE_SCALE_REUSE):
            if fx.const_expr(A_CHUNK != 0):
                c_accum_chunks = fx.flat_divide(
                    c_accum, (MMA_M * MMA_N // 32, A_CHUNK, GROUP_TILE_N // (MMA_N * WAVES_N))
                )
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
    if fx.const_expr(B_CHANNEL_OWNER):
        if fx.const_expr(not RIGHT_IN_REGISTERS):
            # Distribute the (channel, eight-weight K word) pairs over the staging lanes.
            WORDS_PER_CHANNEL = STAGE_K // 8
            B_ACTIVE_THREADS = THREADS_PER_GROUP // 2 if B_CHANNEL_OWNER else THREADS_PER_GROUP
            if fx.const_expr(B_CHANNEL_OWNER):
                assert STAGE_K == MX_BLOCK_K and GROUP_TILE_N * WORDS_PER_CHANNEL == THREADS_PER_GROUP * 2
                WORDS_PER_THREAD = WORDS_PER_CHANNEL
            else:
                WORDS_PER_THREAD = GROUP_TILE_N * WORDS_PER_CHANNEL // THREADS_PER_GROUP
            if fx.const_expr(B_ROWS_ARE_FACTORED):
                b_lds_words = fx.flat_divide(b_group_staging_view, (GROUP_TILE_N, 8))
            b_packed_staging_fragment = fx.make_rmem_tensor(WORDS_PER_THREAD, fx.Uint32)
            SCALE_SLOTS_PER_THREAD = WORDS_PER_THREAD // 2 if B_DECODE_SCALE_REUSE else WORDS_PER_THREAD
            if fx.const_expr(B_CHANNEL_OWNER):
                SCALE_SLOTS_PER_THREAD = 1
            b_scale_staging_fragment = fx.make_rmem_tensor(SCALE_SLOTS_PER_THREAD, fx.Uint8)
    else:
        if fx.const_expr(not B_DECODE_SCALE_REUSE):
            if fx.const_expr(not RIGHT_IN_REGISTERS):
                # Distribute the (channel, eight-weight K word) pairs over the staging lanes.
                WORDS_PER_CHANNEL = STAGE_K // 8
                WORDS_PER_THREAD = GROUP_TILE_N * WORDS_PER_CHANNEL // THREADS_PER_GROUP
                if fx.const_expr(B_ROWS_ARE_FACTORED):
                    b_lds_words = fx.flat_divide(b_group_staging_view, (GROUP_TILE_N, 8))
                b_packed_staging_fragment = fx.make_rmem_tensor(WORDS_PER_THREAD, fx.Uint32)
                b_scale_staging_fragment = fx.make_rmem_tensor(WORDS_PER_THREAD, fx.Uint8)
        else:
            if fx.const_expr(not RIGHT_IN_REGISTERS):
                # Distribute the (channel, eight-weight K word) pairs over the staging lanes.
                WORDS_PER_CHANNEL = STAGE_K // 8
                WORDS_PER_THREAD = GROUP_TILE_N * WORDS_PER_CHANNEL // THREADS_PER_GROUP
                if fx.const_expr(B_LDS_FACTORED):
                    b_lds_words = fx.flat_divide(b_group_staging_view, (GROUP_TILE_N, 8))
                b_packed_staging_fragment = fx.make_rmem_tensor(WORDS_PER_THREAD, fx.Uint32)
                b_scale_staging_fragment = fx.make_rmem_tensor(WORDS_PER_THREAD, fx.Uint8)
    lds_read = copy_128b if STAGE_K == 32 or XOR_LDS != "" else copy_16b
    if fx.const_expr(B_CHANNEL_OWNER):
        a_group_staging_tiled = fx.flat_divide(a_group_staging_view, (GROUP_TILE_M, MMA_K))
    else:
        if fx.const_expr(not B_DECODE_SCALE_REUSE):
            a_group_staging_tiled = fx.flat_divide(a_group_staging_view, (GROUP_TILE_M, MMA_K))
        else:
            CHUNK_TILE_M = A_CHUNK * MMA_M * WAVES_M if A_CHUNK else GROUP_TILE_M
            A_ROW_CHUNKS = GROUP_TILE_M // CHUNK_TILE_M
            a_group_staging_tiled = fx.flat_divide(a_group_staging_view, (CHUNK_TILE_M, MMA_K))
    a_group_staging_mma_initial_view = fx.slice(
        a_group_staging_tiled, (None, None, 0, 0)
    )
    a_r_tile = thread_mma.make_fragment_A(a_group_staging_mma_initial_view)
    if fx.const_expr(B_CHANNEL_OWNER):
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
    else:
        if fx.const_expr(not B_DECODE_SCALE_REUSE):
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
        else:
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
                if fx.const_expr(PREFETCH_A):
                    a_next_tile = fx.make_fragment_like(a_r_tile)
                    a_next_destination = a_lds2reg_thread_copy.retile(a_next_tile)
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

    def load_b_packed_word(local_channel, first_k):
        packed_group_view = b_word_tile(b_packed_buffer, local_channel, first_k, 8, 4)
        thread_copy = b_packed_copy.get_slice(local_channel)
        packed_source = thread_copy.partition_S(packed_group_view)
        packed_registers = fx.make_fragment_like(packed_source)
        fx.copy(b_packed_load, packed_source, packed_registers)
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

    if fx.const_expr(B_CHANNEL_OWNER):
        def prefetch_owned_b(stage_first_k, packed_fragment, scale_fragment):
            if fx.const_expr(UPPER_OWNER):
                local_channel = (thread_id_in_wave_group - B_ACTIVE_THREADS)
            else:
                local_channel = thread_id_in_wave_group
            scale_fragment[0] = load_b_scale(local_channel, stage_first_k)
            for slot in fx.range_constexpr(WORDS_PER_THREAD):
                first_k = stage_first_k + slot * 8
                packed_fragment[slot] = load_b_packed_word(local_channel, first_k)

        def zero_owned_b(packed_fragment, scale_fragment):
            packed_fragment.fill(0)
            scale_fragment.fill(0)

    def prefetch_b_for_lds(stage_first_k):
        if fx.const_expr(B_CHANNEL_OWNER):
            if fx.const_expr(UPPER_OWNER):
                if fx.const_expr(B_CHANNEL_OWNER):
                    if thread_id_in_wave_group >= B_ACTIVE_THREADS:
                        prefetch_owned_b(stage_first_k, b_packed_staging_fragment, b_scale_staging_fragment)
                    else:
                        zero_owned_b(b_packed_staging_fragment, b_scale_staging_fragment)
                else:
                    for slot in fx.range_constexpr(WORDS_PER_THREAD):
                        word = slot * THREADS_PER_GROUP + thread_id_in_wave_group
                        local_channel, word_in_row = _word_coordinates(word, GROUP_TILE_N)
                        first_k = stage_first_k + word_in_row * 8
                        b_packed_staging_fragment[slot] = load_b_packed_word(local_channel, first_k)
                        if fx.const_expr(B_DECODE_SCALE_REUSE):
                            if fx.const_expr(slot % 2 == 0):
                                b_scale_staging_fragment[slot // 2] = load_b_scale(local_channel, first_k)
                        else:
                            b_scale_staging_fragment[slot] = load_b_scale(local_channel, first_k)
            else:
                if fx.const_expr(B_CHANNEL_OWNER):
                    if thread_id_in_wave_group < B_ACTIVE_THREADS:
                        prefetch_owned_b(stage_first_k, b_packed_staging_fragment, b_scale_staging_fragment)
                    else:
                        zero_owned_b(b_packed_staging_fragment, b_scale_staging_fragment)
                else:
                    for slot in fx.range_constexpr(WORDS_PER_THREAD):
                        word = slot * THREADS_PER_GROUP + thread_id_in_wave_group
                        local_channel, word_in_row = _word_coordinates(word, GROUP_TILE_N)
                        first_k = stage_first_k + word_in_row * 8
                        b_packed_staging_fragment[slot] = load_b_packed_word(local_channel, first_k)
                        if fx.const_expr(B_DECODE_SCALE_REUSE):
                            if fx.const_expr(slot % 2 == 0):
                                b_scale_staging_fragment[slot // 2] = load_b_scale(local_channel, first_k)
                        else:
                            b_scale_staging_fragment[slot] = load_b_scale(local_channel, first_k)
        else:
            if fx.const_expr(not B_DECODE_SCALE_REUSE):
                for slot in fx.range_constexpr(WORDS_PER_THREAD):
                    word = slot * THREADS_PER_GROUP + thread_id_in_wave_group
                    local_channel, word_in_row = _word_coordinates(word, GROUP_TILE_N)
                    first_k = stage_first_k + word_in_row * 8
                    b_packed_staging_fragment[slot] = load_b_packed_word(local_channel, first_k)
                    b_scale_staging_fragment[slot] = load_b_scale(local_channel, first_k)
            else:
                for slot in fx.range_constexpr(WORDS_PER_THREAD):
                    word = slot * THREADS_PER_GROUP + thread_id_in_wave_group
                    local_channel, word_in_row = _word_coordinates(word, GROUP_TILE_N)
                    first_k = stage_first_k + word_in_row * 8
                    b_packed_staging_fragment[slot] = load_b_packed_word(local_channel, first_k)
                    if fx.const_expr(B_DECODE_SCALE_REUSE):
                        if fx.const_expr(slot % 2 == 0):
                            b_scale_staging_fragment[slot // 2] = load_b_scale(local_channel, first_k)
                    else:
                        b_scale_staging_fragment[slot] = load_b_scale(local_channel, first_k)

    def load_nonempty_stage(tile_k):
        a_block_view = fx.slice(a_block_tiles, (None, None, block_row, tile_k))
        a_group_tiles = fx.flat_divide(a_block_view, (GROUP_TILE_M, STAGE_K))
        a_group_view = fx.slice(a_group_tiles, (None, None, group_row, 0))
        a_source = a_global_thread_copy.partition_S(a_group_view)
        stage_first_k = tile_k * STAGE_K
        if fx.const_expr(RIGHT_IN_REGISTERS):
            prefetch_b_for_registers(stage_first_k)
        else:
            prefetch_b_for_lds(stage_first_k)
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

    def load_stage(tile_k):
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
                load_nonempty_stage(tile_k)
        else:
            load_nonempty_stage(tile_k)

    def b_stage_word_view(word):
        row, word_in_row = _word_coordinates(word, GROUP_TILE_N)
        if fx.const_expr(B_CHANNEL_OWNER):
            if fx.const_expr(B_ROWS_ARE_FACTORED):
                return fx.slice(b_lds_words, (row, None, 0, word_in_row))
        else:
            if fx.const_expr(not B_DECODE_SCALE_REUSE):
                if fx.const_expr(B_ROWS_ARE_FACTORED):
                    return fx.slice(b_lds_words, (row, None, 0, word_in_row))
            else:
                if fx.const_expr(B_LDS_FACTORED):
                    return fx.slice(b_lds_words, (row, None, 0, word_in_row))
        if fx.const_expr(XOR_LDS == "b"):
            # B publication writes one contiguous decoded word per lane.
            offset = row * STAGE_K + ((row & 7) ^ word_in_row) * 8
        else:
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

    def decode_b_stage_to_registers():
        if fx.const_expr(B_CHANNEL_OWNER):
            if fx.const_expr(UPPER_OWNER):
                if fx.const_expr(B_CHANNEL_OWNER):
                    decoded_words = make_zero_decoded_b()
                    if thread_id_in_wave_group >= B_ACTIVE_THREADS:
                        decoded_words = decode_owned_b(b_packed_staging_fragment, b_scale_staging_fragment)
                    return decoded_words
            else:
                if fx.const_expr(B_CHANNEL_OWNER):
                    decoded_words = make_zero_decoded_b()
                    if thread_id_in_wave_group < B_ACTIVE_THREADS:
                        decoded_words = decode_owned_b(b_packed_staging_fragment, b_scale_staging_fragment)
                    return decoded_words
        decoded_words = []
        if fx.const_expr(B_CHANNEL_OWNER):
            if fx.const_expr(B_DECODE_SCALE_REUSE):
                for scale_slot in fx.range_constexpr(WORDS_PER_THREAD // 2):
                    scale_byte = fx.Uint8(b_scale_staging_fragment[scale_slot]).to(fx.Int32)
                    tables = _bf16_tables(scale_byte)
                    for within_scale in fx.range_constexpr(2):
                        slot = scale_slot * 2 + within_scale
                        packed_word = fx.Uint32(b_packed_staging_fragment[slot])
                        decoded_word = fx.make_rmem_tensor(8, fx.BFloat16)
                        _decode_mxfp4_word_with_tables(packed_word, scale_byte, decoded_word, tables)
                        decoded_words.append(decoded_word.load())
            else:
                for slot in fx.range_constexpr(WORDS_PER_THREAD):
                    packed_word = fx.Uint32(b_packed_staging_fragment[slot])
                    scale_byte = fx.Uint8(b_scale_staging_fragment[slot]).to(fx.Int32)
                    decoded_word = fx.make_rmem_tensor(8, fx.BFloat16)
                    _decode_mxfp4_word(packed_word, scale_byte, decoded_word)
                    decoded_words.append(decoded_word.load())
        else:
            if fx.const_expr(not B_DECODE_SCALE_REUSE):
                for slot in fx.range_constexpr(WORDS_PER_THREAD):
                    packed_word = fx.Uint32(b_packed_staging_fragment[slot])
                    scale_byte = fx.Uint8(b_scale_staging_fragment[slot]).to(fx.Int32)
                    decoded_word = fx.make_rmem_tensor(8, fx.BFloat16)
                    _decode_mxfp4_word(packed_word, scale_byte, decoded_word)
                    decoded_words.append(decoded_word.load())
            else:
                if fx.const_expr(B_DECODE_SCALE_REUSE):
                    for scale_slot in fx.range_constexpr(WORDS_PER_THREAD // 2):
                        scale_byte = fx.Uint8(b_scale_staging_fragment[scale_slot]).to(fx.Int32)
                        tables = _bf16_tables(scale_byte)
                        for within_scale in fx.range_constexpr(2):
                            slot = scale_slot * 2 + within_scale
                            packed_word = fx.Uint32(b_packed_staging_fragment[slot])
                            decoded_word = fx.make_rmem_tensor(8, fx.BFloat16)
                            _decode_mxfp4_word_with_tables(packed_word, scale_byte, decoded_word, tables)
                            decoded_words.append(decoded_word.load())
                else:
                    for slot in fx.range_constexpr(WORDS_PER_THREAD):
                        packed_word = fx.Uint32(b_packed_staging_fragment[slot])
                        scale_byte = fx.Uint8(b_scale_staging_fragment[slot]).to(fx.Int32)
                        decoded_word = fx.make_rmem_tensor(8, fx.BFloat16)
                        _decode_mxfp4_word(packed_word, scale_byte, decoded_word)
                        decoded_words.append(decoded_word.load())
        return tuple(decoded_words)

    if fx.const_expr(B_CHANNEL_OWNER):
        def decode_owned_b(packed_fragment, scale_fragment):
            scale_byte = fx.Uint8(scale_fragment[0]).to(fx.Int32)
            if fx.const_expr(B_CHANNEL_OWNER_HOIST_SCALE_GUARD):
                # All four K words owned by a lane use the one scale for this
                # 32-value K group. Check normal-vs-edge once, then decode the
                # whole word bundle under the same branch.
                destinations = [
                    fx.make_rmem_tensor(8, fx.BFloat16)
                    for _ in fx.range_constexpr(WORDS_PER_THREAD)
                ]
                normal_scale = (scale_byte >= 2) & (scale_byte <= 252)
                decode = scf.IfOp(normal_scale.ir_value(), [], has_else=True)
                with ir.InsertionPoint(decode.then_block):
                    tables = _bf16_tables(scale_byte)
                    for slot in fx.range_constexpr(WORDS_PER_THREAD):
                        packed_word = fx.Uint32(packed_fragment[slot])
                        destinations[slot].store(_decode_bf16_word(packed_word, tables))
                    scf.yield_([])
                with ir.InsertionPoint(decode.else_block):
                    for slot in fx.range_constexpr(WORDS_PER_THREAD):
                        packed_word = fx.Uint32(packed_fragment[slot])
                        values = _decode_edge_word(packed_word, scale_byte)
                        for value_id in fx.range_constexpr(8):
                            destinations[slot][value_id] = values[value_id]
                    scf.yield_([])
                return tuple(destination.load() for destination in destinations)
            result = []
            tables = _bf16_tables(scale_byte)
            for slot in fx.range_constexpr(WORDS_PER_THREAD):
                packed_word = fx.Uint32(packed_fragment[slot])
                decoded_word = fx.make_rmem_tensor(8, fx.BFloat16)
                _decode_mxfp4_word_with_tables(packed_word, scale_byte, decoded_word, tables)
                result.append(decoded_word.load())
            return tuple(result)

        def make_zero_decoded_b():
            result = []
            for _ in fx.range_constexpr(WORDS_PER_THREAD):
                decoded_word = fx.make_rmem_tensor(8, fx.BFloat16)
                decoded_word.fill(0)
                result.append(decoded_word.load())
            return tuple(result)

    def publish_b_to_lds(buffer_slot, decoded_words):
        if fx.const_expr(B_CHANNEL_OWNER):
            if fx.const_expr(UPPER_OWNER):
                if fx.const_expr(B_CHANNEL_OWNER):
                    if thread_id_in_wave_group >= B_ACTIVE_THREADS:
                        publish_owned_b(buffer_slot, decoded_words)
                else:
                    for slot in fx.range_constexpr(WORDS_PER_THREAD):
                        word = slot * THREADS_PER_GROUP + thread_id_in_wave_group
                        b_decoded_fragment = fx.make_rmem_tensor(8, fx.BFloat16)
                        if fx.const_expr(B_DECODE_PREFETCH):
                            b_decoded_fragment.store(decoded_words[slot])
                        else:
                            packed_word = fx.Uint32(b_packed_staging_fragment[slot])
                            scale_byte = fx.Uint8(b_scale_staging_fragment[slot]).to(fx.Int32)
                            _decode_mxfp4_word(packed_word, scale_byte, b_decoded_fragment)
                        b_lds_destination = _slot_view(
                            b_stage_word_view(word), buffer_slot, B_SLOT_STRIDE
                        )
                        fx.copy(copy_128b, b_decoded_fragment, b_lds_destination)
            else:
                if fx.const_expr(B_CHANNEL_OWNER):
                    if thread_id_in_wave_group < B_ACTIVE_THREADS:
                        publish_owned_b(buffer_slot, decoded_words)
                else:
                    for slot in fx.range_constexpr(WORDS_PER_THREAD):
                        word = slot * THREADS_PER_GROUP + thread_id_in_wave_group
                        b_decoded_fragment = fx.make_rmem_tensor(8, fx.BFloat16)
                        if fx.const_expr(B_DECODE_PREFETCH):
                            b_decoded_fragment.store(decoded_words[slot])
                        else:
                            packed_word = fx.Uint32(b_packed_staging_fragment[slot])
                            scale_byte = fx.Uint8(b_scale_staging_fragment[slot]).to(fx.Int32)
                            _decode_mxfp4_word(packed_word, scale_byte, b_decoded_fragment)
                        b_lds_destination = _slot_view(
                            b_stage_word_view(word), buffer_slot, B_SLOT_STRIDE
                        )
                        fx.copy(copy_128b, b_decoded_fragment, b_lds_destination)
        else:
            for slot in fx.range_constexpr(WORDS_PER_THREAD):
                word = slot * THREADS_PER_GROUP + thread_id_in_wave_group
                b_decoded_fragment = fx.make_rmem_tensor(8, fx.BFloat16)
                if fx.const_expr(B_DECODE_PREFETCH):
                    b_decoded_fragment.store(decoded_words[slot])
                else:
                    packed_word = fx.Uint32(b_packed_staging_fragment[slot])
                    scale_byte = fx.Uint8(b_scale_staging_fragment[slot]).to(fx.Int32)
                    _decode_mxfp4_word(packed_word, scale_byte, b_decoded_fragment)
                b_lds_destination = _slot_view(
                    b_stage_word_view(word), buffer_slot, B_SLOT_STRIDE
                )
                fx.copy(copy_128b, b_decoded_fragment, b_lds_destination)

    if fx.const_expr(B_CHANNEL_OWNER):
        def publish_owned_b(buffer_slot, decoded_words):
            if fx.const_expr(UPPER_OWNER):
                for slot in fx.range_constexpr(WORDS_PER_THREAD):
                    word = slot * B_ACTIVE_THREADS + (thread_id_in_wave_group - B_ACTIVE_THREADS)
                    b_decoded_fragment = fx.make_rmem_tensor(8, fx.BFloat16)
                    if fx.const_expr(B_DECODE_PREFETCH):
                        b_decoded_fragment.store(decoded_words[slot])
                    else:
                        packed_word = fx.Uint32(b_packed_staging_fragment[slot])
                        scale_byte = fx.Uint8(b_scale_staging_fragment[0]).to(fx.Int32)
                        _decode_mxfp4_word(packed_word, scale_byte, b_decoded_fragment)
                    b_lds_destination = _slot_view(
                        b_stage_word_view(word), buffer_slot, B_SLOT_STRIDE
                    )
                    fx.copy(copy_128b, b_decoded_fragment, b_lds_destination)
            else:
                for slot in fx.range_constexpr(WORDS_PER_THREAD):
                    word = slot * B_ACTIVE_THREADS + thread_id_in_wave_group
                    b_decoded_fragment = fx.make_rmem_tensor(8, fx.BFloat16)
                    if fx.const_expr(B_DECODE_PREFETCH):
                        b_decoded_fragment.store(decoded_words[slot])
                    else:
                        packed_word = fx.Uint32(b_packed_staging_fragment[slot])
                        scale_byte = fx.Uint8(b_scale_staging_fragment[0]).to(fx.Int32)
                        _decode_mxfp4_word(packed_word, scale_byte, b_decoded_fragment)
                    b_lds_destination = _slot_view(
                        b_stage_word_view(word), buffer_slot, B_SLOT_STRIDE
                    )
                    fx.copy(copy_128b, b_decoded_fragment, b_lds_destination)

    def publish_stage(buffer_slot, decoded_b_stage):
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
            if fx.const_expr(B_DECODE_PREFETCH):
                publish_b_to_lds(buffer_slot, decoded_b_stage)
            else:
                # Keep control behavior: decode during LDS publication.
                publish_b_to_lds(buffer_slot, decode_b_stage_to_registers())
        lds_barrier()

    if fx.const_expr(not B_CHANNEL_OWNER):
        if fx.const_expr(B_DECODE_SCALE_REUSE):
            def read_a_chunk(a_slot_tiled, inner_k, chunk, destination):
                a_mma_view = fx.slice(a_slot_tiled, (None, None, chunk, inner_k))
                a_source = a_lds2reg_thread_copy.partition_S(a_mma_view)
                fx.copy(copy_16b, a_source, destination)
    def compute_stage(buffer_slot):
        if fx.const_expr(not RIGHT_IN_REGISTERS):
            b_slot_tiled = _slot_view(b_group_staging_tiled, buffer_slot, B_SLOT_STRIDE)
        if fx.const_expr(not LEFT_IN_REGISTERS):
            a_slot_tiled = _slot_view(a_group_staging_tiled, buffer_slot, A_SLOT_STRIDE)
        if fx.const_expr(B_CHANNEL_OWNER):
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
            if fx.const_expr(not B_DECODE_SCALE_REUSE):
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
                    if fx.const_expr(RIGHT_IN_REGISTERS):
                        b_source = fx.slice(b_compute_tiled, (None, None, None, 0, 0, inner_k))
                    else:
                        b_mma_view = fx.slice(b_slot_tiled, (None, None, 0, inner_k))
                        b_source = b_lds2reg_thread_copy.partition_S(b_mma_view)
                    if fx.const_expr(A_CHUNK != 0):
                        fx.copy(copy_16b, b_source, b_r_destination)
                        if fx.const_expr(PREFETCH_A):
                            read_a_chunk(a_slot_tiled, inner_k, 0, a_r_destination)
                        for chunk in fx.range_constexpr(A_ROW_CHUNKS):
                            a_current = a_r_tile
                            if fx.const_expr(PREFETCH_A):
                                if fx.const_expr(chunk % 2):
                                    a_current = a_next_tile
                                    a_other_destination = a_r_destination
                                else:
                                    a_other_destination = a_next_destination
                                if fx.const_expr(chunk + 1 < A_ROW_CHUNKS):
                                    read_a_chunk(a_slot_tiled, inner_k, chunk + 1, a_other_destination)
                                    # Keep the next LDS read ahead of the intervening WMMA instructions.
                                    fx.rocdl.sched_barrier(0)
                            else:
                                read_a_chunk(a_slot_tiled, inner_k, chunk, a_r_destination)
                            c_chunk = fx.slice(c_accum_chunks, (None, None, None, 0, chunk, 0))
                            fx.gemm(mma_atom, c_chunk, a_current, b_r_tile, c_chunk)
                            if fx.const_expr(PREFETCH_A):
                                fx.rocdl.sched_barrier(0)
                    else:
                        if fx.const_expr(LEFT_IN_REGISTERS):
                            a_source = fx.slice(a_compute_tiled, (None, None, None, 0, 0, inner_k))
                            fx.copy(copy_16b, a_source, a_r_destination)
                        else:
                            read_a_chunk(a_slot_tiled, inner_k, 0, a_r_destination)
                        fx.copy(copy_16b, b_source, b_r_destination)
                        fx.gemm(mma_atom, c_accum, a_r_tile, b_r_tile, c_accum)

    tiles_per_split = fx.ceildiv(k, STAGE_K * SPLIT_K).value
    initial_tile_k = split_id * tiles_per_split
    load_stage(initial_tile_k)
    if fx.const_expr(B_DECODE_PREFETCH):
        decoded_initial_b = decode_b_stage_to_registers()
    else:
        decoded_initial_b = ()
    publish_stage(0, decoded_initial_b)
    def advance(relative_tile, slot_tile):
        load_stage(initial_tile_k + relative_tile)
        if fx.const_expr(B_DECODE_PREFETCH):
            decoded_next_b = decode_b_stage_to_registers()
        else:
            decoded_next_b = ()
        compute_stage(_lds_slot(slot_tile - 1, LDS_BUFFERS))
        if fx.const_expr(LDS_BUFFERS == 1):
            # Every wave must finish reading before publication reuses this slot.
            lds_barrier()
        publish_stage(_lds_slot(slot_tile, LDS_BUFFERS), decoded_next_b)

    # With an odd wave count the B owner boundary splits a wave. On
    # gfx1151 with FlyDSL 0.6.0 the single-step loop can publish invalid
    # values from that wave. Pair the steps and peel any remaining stage.
    half_wave_owner = B_CHANNEL_OWNER and GROUP_TILE_N % 32 != 0
    loop_unroll = 2 if half_wave_owner and K_UNROLL == 1 else K_UNROLL
    last_tile = tiles_per_split - 1
    full_groups, tail_stages = divmod(last_tile, loop_unroll)
    for group_k in range(full_groups):
        for step in fx.range_constexpr(loop_unroll):
            relative_tile = group_k * loop_unroll + step + 1
            if fx.const_expr(loop_unroll % LDS_BUFFERS == 0):
                # Each group repeats the same slot cycle with constant offsets.
                advance(relative_tile, step + 1)
            else:
                advance(relative_tile, relative_tile)
    for tail in fx.range_constexpr(tail_stages):
        relative_tile = full_groups * loop_unroll + tail + 1
        advance(relative_tile, relative_tile)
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
    B_DECODE_PREFETCH: fx.Constexpr = False,
    B_DECODE_SCALE_REUSE: fx.Constexpr = False,
    FRAGMENT_MAJOR_LDS: fx.Constexpr = "",
    WMMA_A_CHUNK: fx.Constexpr = 0,
    WMMA_A_PIPELINE: fx.Constexpr = False,
    XOR_LDS: fx.Constexpr = "",
    UPPER_OWNER: fx.Constexpr = False,
    B_CHANNEL_OWNER: fx.Constexpr = False,
    B_CHANNEL_OWNER_HOIST_SCALE_GUARD: fx.Constexpr = False,
):
    WAVE_GROUPS = WAVE_GROUPS_M * WAVE_GROUPS_N
    BLOCK_M = GROUP_TILE_M * WAVE_GROUPS_M
    BLOCK_N = GROUP_TILE_N * WAVE_GROUPS_N
    THREADS_PER_GROUP = 32 * WAVES_M * WAVES_N
    THREADS_PER_BLOCK = THREADS_PER_GROUP * WAVE_GROUPS
    rows = _row_extent(a, m)
    assert k % MX_BLOCK_K == 0, "MXFP4 requires complete 32-weight groups along K"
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
        B_DECODE_PREFETCH=B_DECODE_PREFETCH,
        B_DECODE_SCALE_REUSE=B_DECODE_SCALE_REUSE,
        FRAGMENT_MAJOR_LDS=FRAGMENT_MAJOR_LDS,
        WMMA_A_CHUNK=WMMA_A_CHUNK,
        WMMA_A_PIPELINE=WMMA_A_PIPELINE,
        XOR_LDS=XOR_LDS,
        UPPER_OWNER=UPPER_OWNER,
        B_CHANNEL_OWNER=B_CHANNEL_OWNER,
        B_CHANNEL_OWNER_HOIST_SCALE_GUARD=B_CHANNEL_OWNER_HOIST_SCALE_GUARD,
    ).launch(
        grid=(
            fx.ceildiv(rows, BLOCK_M) * fx.ceildiv(n, BLOCK_N) * SPLIT_K,
            1,
            1,
        ),
        block=(THREADS_PER_BLOCK, 1, 1),
        stream=stream,
    )
