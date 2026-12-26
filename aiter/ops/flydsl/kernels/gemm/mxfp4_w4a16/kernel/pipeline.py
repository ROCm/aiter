# SPDX-License-Identifier: MIT

"""Prefetched WMMA with two or four packed words per scale lookup."""

from dataclasses import dataclass
from typing import Literal

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, scf

from .common import (
    RUNTIME_M,
    Rdna3Mxfp4W4a16WmmaBaseConfig,
    _bf16_tables,
    _copy_valid_columns,
    _decode_mxfp4_word,
    _lds_slot,
    _make_b_loaders,
    _reduce_split_k,
    _row_extent,
    _runtime_m_output_tile,
    _slot_view,
    _store_output,
    _word_coordinates,
)


@dataclass(frozen=True)
class Rdna3Mxfp4W4a16PipelineConfig(Rdna3Mxfp4W4a16WmmaBaseConfig):
    b_decode_mode: Literal["prefetch2", "prefetch4"] = "prefetch2"
    wmma_a_pipeline: bool = False

    @property
    def uses_xor(self):
        return self.lds_mode in ("xor_a", "xor_b")

    def _validate_variant(self, shape):
        decode = self.b_decode_mode
        if decode not in ("prefetch2", "prefetch4"):
            raise ValueError("Pipeline requires prefetch2 or prefetch4")
        bm, bn, bk = self.group_tile_m, self.group_tile_n, self.stage_k
        # Register slots advance by compute_threads K8 words. Each pair or
        # quartet must stay within one channel and its 32-weight scale block.
        if decode == "prefetch2" and (bk % 32 or self.compute_threads not in (bn, 2 * bn)):
            raise ValueError("Two-word prefetch requires one or two lanes per B channel and whole K32 stages")
        if decode == "prefetch4" and (bk != 32 or bn != self.compute_threads):
            raise ValueError("Four-word prefetch requires one lane per B channel and a K32 stage")
        if self.uses_xor and (
            bk != 64 or decode != "prefetch2" or self.left_in_registers
            or self.lds_buffers != 1 or self.wmma_a_pipeline
        ):
            raise ValueError("XOR layout requires a single K64 stage with both operands in LDS")
        if type(self.wmma_a_pipeline) is not bool or (
            self.wmma_a_pipeline and (
                decode != "prefetch2" or self.left_in_registers
                or bm <= 16 * self.waves_per_group_m
            )
        ):
            raise ValueError("Pipelined WMMA A requires staged A and at least two row fragments per wave")


def _create_staging_views(
    a_group_global_view,
    GROUP_TILE_M,
    GROUP_TILE_N,
    STAGE_K,
    LEFT_IN_REGISTERS,
    A_ROW_LAYOUT,
    B_ROW_LAYOUT,
    LDS_BUFFERS,
    PREFETCH_A,
):
    A_LDS_STRIDE, B_LDS_STRIDE = A_ROW_LAYOUT[2], B_ROW_LAYOUT[2]

    @fx.struct
    class BSharedStorage:
        b: fx.Array[
            fx.BFloat16, LDS_BUFFERS * B_LDS_STRIDE * GROUP_TILE_N, 16
        ]

    @fx.struct
    class BothSharedStorage:
        a: fx.Array[
            fx.BFloat16, LDS_BUFFERS * GROUP_TILE_M * A_LDS_STRIDE, 16
        ]
        b: fx.Array[
            fx.BFloat16, LDS_BUFFERS * B_LDS_STRIDE * GROUP_TILE_N, 16
        ]

    if fx.const_expr(LEFT_IN_REGISTERS):
        lds = fx.SharedAllocator().allocate(BSharedStorage).peek()
    else:
        lds = fx.SharedAllocator().allocate(BothSharedStorage).peek()

    def operand_view(storage, rows, row_layout, fragment_major):
        row_shape, row_strides, _ = row_layout
        if fx.const_expr(fragment_major):
            # Keep each eight-BF16 vector contiguous across producer and WMMA copies.
            layout = fx.make_layout(
                (rows, (8, STAGE_K // 8)),
                (8, (1, rows * 8)),
            )
        else:
            layout = fx.make_layout(
                (row_shape, STAGE_K),
                (row_strides, 1),
            )
        return storage.view(layout)

    a_group_staging_view = a_group_global_view
    if fx.const_expr(not LEFT_IN_REGISTERS):
        a_group_staging_view = operand_view(
            lds.a, GROUP_TILE_M, A_ROW_LAYOUT, False
        )
    b_group_staging_view = operand_view(
        lds.b, GROUP_TILE_N, B_ROW_LAYOUT, PREFETCH_A
    )
    return a_group_staging_view, b_group_staging_view


@flyc.kernel
def _matmul_pipeline(
    a: fx.Tensor,
    b_packed: fx.Tensor,
    b_scales: fx.Tensor,
    c: fx.Tensor,
    partials,
    counters,
    m: fx.Constexpr,
    n: fx.Constexpr,
    k: fx.Constexpr,
    config: fx.Constexpr,
):
    GROUP_TILE_M = config.group_tile_m
    GROUP_TILE_N = config.group_tile_n
    STAGE_K = config.stage_k
    WAVES_M = config.waves_per_group_m
    WAVES_N = config.waves_per_group_n
    K_UNROLL = config.k_unroll
    LEFT_IN_REGISTERS = config.left_in_registers
    SPLIT_K = config.split_k
    A_ROW_LAYOUT = config.lds_rows(GROUP_TILE_M, "a")
    B_ROW_LAYOUT = config.lds_rows(GROUP_TILE_N, "b")
    LDS_BUFFERS = config.lds_buffers

    MMA_M, MMA_N, MMA_K = 16, 16, 16
    # Pipelining one A fragment at a time uses a fragment-major B layout.
    PREFETCH_A = config.wmma_a_pipeline
    WORDS_PER_SCALE = 4 if config.b_decode_mode == "prefetch4" else 2
    THREADS_PER_GROUP = 32 * WAVES_M * WAVES_N
    thread_id_in_wave_group = fx.thread_idx.x
    B_ROW_PADDING = B_ROW_LAYOUT[2] - STAGE_K
    B_LDS_FACTORED = isinstance(B_ROW_LAYOUT[0], tuple) or PREFETCH_A
    lds_address_spaces = ir.ArrayAttr.get(
        [ir.Attribute.parse("#gpu.address_space<workgroup>")]
    )

    def lds_barrier():
        fx.barrier(address_spaces=lds_address_spaces, scope=gpu.BarrierScope.Workgroup)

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
    HAS_K_TAIL = k % STAGE_K != 0
    HAS_N_TAIL = n % GROUP_TILE_N != 0
    if fx.const_expr(HAS_K_TAIL):
        a_coordinates = fx.make_view(
            fx.make_int_tuple((0, 0)), fx.make_identity_layout((rows, k))
        )
        a_coordinate_tiles = fx.flat_divide(a_coordinates, (GROUP_TILE_M, STAGE_K))
    c_coordinate_tiles = None
    if fx.const_expr(HAS_N_TAIL):
        c_coordinates = fx.make_view(
            fx.make_int_tuple((0, 0)), fx.make_identity_layout((rows, n))
        )
        c_coordinate_tiles = fx.flat_divide(c_coordinates, (GROUP_TILE_M, GROUP_TILE_N))
    c_block_tiles = fx.flat_divide(c_global_view, (GROUP_TILE_M, GROUP_TILE_N))
    blocks_n = fx.size(c_block_tiles.shape[3]).to_py_value()
    output_block_id = fx.block_idx.x // SPLIT_K
    split_id = fx.block_idx.x % SPLIT_K
    if fx.const_expr(m == RUNTIME_M):
        blocks_m = fx.Int32(fx.ceildiv(rows, GROUP_TILE_M))
        block_row, block_col = _runtime_m_output_tile(
            output_block_id, blocks_m, blocks_n, config.traversal_group_m
        )
    else:
        blocks_m = fx.size(c_block_tiles.shape[2]).to_py_value()
        group_m_width = min(config.traversal_group_m, blocks_m)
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

    c_block_view = fx.slice(c_block_tiles, (None, None, block_row, block_col))
    c_group_tiles = fx.flat_divide(c_block_view, (GROUP_TILE_M, GROUP_TILE_N))
    c_group_view = fx.slice(c_group_tiles, (None, None, 0, 0))
    output_group_layout = fx.make_layout(
        (blocks_m, blocks_n),
        (blocks_n, 1),
    )
    flat_group_id = fx.get_scalar(
        fx.crd2idx((block_row, block_col), output_group_layout)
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
    load_b_packed_word, load_b_scale = _make_b_loaders(
        b_packed_buffer, b_scales_buffer, block_col, n, k, config
    )
    a_block_model = fx.slice(a_block_tiles, (None, None, 0, 0))
    a_group_models = fx.flat_divide(a_block_model, (GROUP_TILE_M, STAGE_K))
    a_group_global_view = fx.slice(a_group_models, (None, None, 0, 0))
    a_group_staging_view, b_group_staging_view = _create_staging_views(
        a_group_global_view,
        GROUP_TILE_M,
        GROUP_TILE_N,
        STAGE_K,
        LEFT_IN_REGISTERS,
        A_ROW_LAYOUT,
        B_ROW_LAYOUT,
        LDS_BUFFERS,
        PREFETCH_A,
    )
    if fx.const_expr(config.uses_xor):
        # A K64 row has eight 16-byte vectors. XOR the row's low three
        # bits into the vector index, keeping each eight-BF16 copy aligned.
        swizzle = fx.static(fx.SwizzleType.get(3, 3, 3))
        if fx.const_expr(config.lds_mode == "xor_a"):
            layout = fx.make_composed_layout(swizzle, 0, a_group_staging_view.layout)
            a_group_staging_view = fx.make_view(fx.get_iter(a_group_staging_view), layout)
        else:
            layout = fx.make_composed_layout(swizzle, 0, b_group_staging_view.layout)
            b_group_staging_view = fx.make_view(fx.get_iter(b_group_staging_view), layout)
    A_SLOT_STRIDE = GROUP_TILE_M * A_ROW_LAYOUT[2]
    B_SLOT_STRIDE = GROUP_TILE_N * B_ROW_LAYOUT[2]
    thread_mma = mma.thr_slice(thread_id_in_wave_group)
    c_accum = thread_mma.make_fragment_C(c_group_view)
    c_accum.fill(0)
    if fx.const_expr(PREFETCH_A):
        c_accum_chunks = fx.flat_divide(
            c_accum, (MMA_M * MMA_N // 32, 1, GROUP_TILE_N // (MMA_N * WAVES_N))
        )
    staging_value_layout = fx.make_ordered_layout((1, 8), (1, 0))
    a_gmem_load = fx.make_copy_atom(
        fx.rocdl.BufferCopy128b(0), fx.BFloat16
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
    # Distribute the (channel, eight-weight K word) pairs over the staging lanes.
    WORDS_PER_CHANNEL = STAGE_K // 8
    WORDS_PER_THREAD = GROUP_TILE_N * WORDS_PER_CHANNEL // THREADS_PER_GROUP
    if fx.const_expr(B_LDS_FACTORED):
        b_lds_words = fx.flat_divide(b_group_staging_view, (GROUP_TILE_N, 8))
    b_packed_staging_fragment = fx.make_rmem_tensor(WORDS_PER_THREAD, fx.Uint32)
    b_scale_staging_fragment = fx.make_rmem_tensor(WORDS_PER_THREAD // WORDS_PER_SCALE, fx.Uint8)
    lds_read = copy_128b if STAGE_K == 32 or config.uses_xor else copy_16b
    CHUNK_TILE_M = MMA_M * WAVES_M if PREFETCH_A else GROUP_TILE_M
    A_ROW_CHUNKS = GROUP_TILE_M // CHUNK_TILE_M
    a_group_staging_tiled = fx.flat_divide(a_group_staging_view, (CHUNK_TILE_M, MMA_K))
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
        if fx.const_expr(PREFETCH_A):
            a_next_tile = fx.make_fragment_like(a_r_tile)
            a_next_destination = a_lds2reg_thread_copy.retile(a_next_tile)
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

    def prefetch_b_for_lds(stage_first_k):
        for slot in fx.range_constexpr(WORDS_PER_THREAD):
            word = slot * THREADS_PER_GROUP + thread_id_in_wave_group
            local_channel, word_in_row = _word_coordinates(word, GROUP_TILE_N)
            first_k = stage_first_k + word_in_row * 8
            b_packed_staging_fragment[slot] = load_b_packed_word(local_channel, first_k)
            if fx.const_expr(slot % WORDS_PER_SCALE == 0):
                b_scale_staging_fragment[slot // WORDS_PER_SCALE] = load_b_scale(local_channel, first_k)

    def load_nonempty_stage(tile_k):
        a_block_view = fx.slice(a_block_tiles, (None, None, block_row, tile_k))
        a_group_tiles = fx.flat_divide(a_block_view, (GROUP_TILE_M, STAGE_K))
        a_group_view = fx.slice(a_group_tiles, (None, None, 0, 0))
        a_source = a_global_thread_copy.partition_S(a_group_view)
        stage_first_k = tile_k * STAGE_K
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
                    coordinate_groups, (None, None, 0, 0)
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
            b_packed_staging_fragment.fill(0)
            b_scale_staging_fragment.fill(0)
            if stage_exists:
                load_nonempty_stage(tile_k)
        else:
            load_nonempty_stage(tile_k)

    def b_stage_word_view(word):
        row, word_in_row = _word_coordinates(word, GROUP_TILE_N)
        if fx.const_expr(B_LDS_FACTORED):
            return fx.slice(b_lds_words, (row, None, 0, word_in_row))
        if fx.const_expr(config.lds_mode == "xor_b"):
            # B publication writes one contiguous decoded word per lane.
            offset = row * STAGE_K + ((row & 7) ^ word_in_row) * 8
        else:
            offset = row * (STAGE_K + B_ROW_PADDING) + word_in_row * 8
        return fx.make_view(
            fx.get_iter(b_group_staging_view) + offset, fx.make_layout(8, 1)
        )

    def decode_b_stage_to_registers():
        decoded_words = []
        for scale_slot in fx.range_constexpr(WORDS_PER_THREAD // WORDS_PER_SCALE):
            scale_byte = fx.Uint8(b_scale_staging_fragment[scale_slot]).to(fx.Int32)
            tables = _bf16_tables(
                scale_byte, WORDS_PER_SCALE == 4 and LEFT_IN_REGISTERS and SPLIT_K == 1
            )
            for within_scale in fx.range_constexpr(WORDS_PER_SCALE):
                slot = scale_slot * WORDS_PER_SCALE + within_scale
                packed_word = fx.Uint32(b_packed_staging_fragment[slot])
                decoded_word = fx.make_rmem_tensor(8, fx.BFloat16)
                _decode_mxfp4_word(packed_word, scale_byte, decoded_word, tables)
                decoded_words.append(decoded_word.load())
        return tuple(decoded_words)

    def publish_b_to_lds(buffer_slot, decoded_words):
        for slot in fx.range_constexpr(WORDS_PER_THREAD):
            word = slot * THREADS_PER_GROUP + thread_id_in_wave_group
            b_decoded_fragment = fx.make_rmem_tensor(8, fx.BFloat16)
            b_decoded_fragment.store(decoded_words[slot])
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
        publish_b_to_lds(buffer_slot, decoded_b_stage)
        lds_barrier()

    def a_chunk_source(a_slot_tiled, inner_k, chunk):
        a_mma_view = fx.slice(a_slot_tiled, (None, None, chunk, inner_k))
        return a_lds2reg_thread_copy.partition_S(a_mma_view)

    def compute_stage(buffer_slot):
        b_slot_tiled = _slot_view(b_group_staging_tiled, buffer_slot, B_SLOT_STRIDE)
        if fx.const_expr(not LEFT_IN_REGISTERS):
            a_slot_tiled = _slot_view(a_group_staging_tiled, buffer_slot, A_SLOT_STRIDE)
        for inner_k in fx.range_constexpr(STAGE_K // MMA_K):
            # The order of the LDS address calculations affects gfx1151
            # register allocation. Prepare A first for four-word decode.
            if fx.const_expr(WORDS_PER_SCALE == 4 and not LEFT_IN_REGISTERS):
                a_source = a_chunk_source(a_slot_tiled, inner_k, 0)
            b_mma_view = fx.slice(b_slot_tiled, (None, None, 0, inner_k))
            b_source = b_lds2reg_thread_copy.partition_S(b_mma_view)
            if fx.const_expr(PREFETCH_A):
                fx.copy(copy_16b, b_source, b_r_destination)
                fx.copy(copy_16b, a_chunk_source(a_slot_tiled, inner_k, 0), a_r_destination)
                for chunk in fx.range_constexpr(A_ROW_CHUNKS):
                    if fx.const_expr(chunk % 2):
                        a_current = a_next_tile
                        a_other_destination = a_r_destination
                    else:
                        a_current = a_r_tile
                        a_other_destination = a_next_destination
                    if fx.const_expr(chunk + 1 < A_ROW_CHUNKS):
                        fx.copy(copy_16b, a_chunk_source(a_slot_tiled, inner_k, chunk + 1), a_other_destination)
                        # Keep the next LDS read ahead of the intervening WMMA instructions.
                        fx.rocdl.sched_barrier(0)
                    c_chunk = fx.slice(c_accum_chunks, (None, None, None, 0, chunk, 0))
                    fx.gemm(mma_atom, c_chunk, a_current, b_r_tile, c_chunk)
                    fx.rocdl.sched_barrier(0)
            else:
                if fx.const_expr(LEFT_IN_REGISTERS):
                    a_source = fx.slice(a_compute_tiled, (None, None, None, 0, 0, inner_k))
                elif fx.const_expr(WORDS_PER_SCALE == 2):
                    a_source = a_chunk_source(a_slot_tiled, inner_k, 0)
                fx.copy(copy_16b, a_source, a_r_destination)
                fx.copy(copy_16b, b_source, b_r_destination)
                fx.gemm(mma_atom, c_accum, a_r_tile, b_r_tile, c_accum)

    tiles_per_split = fx.ceildiv(k, STAGE_K * SPLIT_K).value
    initial_tile_k = split_id * tiles_per_split
    load_stage(initial_tile_k)
    decoded_initial_b = decode_b_stage_to_registers()
    publish_stage(0, decoded_initial_b)

    def advance(relative_tile, slot_tile):
        load_stage(initial_tile_k + relative_tile)
        decoded_next_b = decode_b_stage_to_registers()
        compute_stage(_lds_slot(slot_tile - 1, LDS_BUFFERS))
        if fx.const_expr(LDS_BUFFERS == 1):
            # Every wave must finish reading before publication reuses this slot.
            lds_barrier()
        publish_stage(_lds_slot(slot_tile, LDS_BUFFERS), decoded_next_b)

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
    compute_stage(_lds_slot(last_tile, LDS_BUFFERS))
    lds_barrier()

    def store_output():
        _store_output(
            c_accum, c_group_view, mma, thread_id_in_wave_group, n, config,
            c_coordinate_tiles, block_row, block_col, 0, block_col,
        )

    if SPLIT_K == 1:
        store_output()
    else:
        _reduce_split_k(
            c_accum, partials, counters, flat_group_id, split_id, thread_id_in_wave_group,
            config, store_output,
        )
