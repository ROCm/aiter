# SPDX-License-Identifier: MIT

"""RDNA3 MXFP4 GPU source from FlyDSL layout notes lesson 07 (6d29920)."""

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm, scf
from flydsl.expr.typing import Vector

MX_BLOCK_K = 32
# A negative constexpr requests the row extent from the input tensor descriptor.
RUNTIME_M = -1


def _word_coordinates(word, tile_n):
    local_channel = word % tile_n
    word_in_row = word // tile_n
    return local_channel, word_in_row


def _row_extent(a, m):
    return fx.Int32(fx.get_scalar(a.shape[0])) if m == RUNTIME_M else m


def _runtime_m_output_tile(tile, rows, columns, group_m, serpentine=False):
    group = tile // (group_m * columns)
    local = tile % (group_m * columns)
    if group_m == 1:
        row, column = group, local
    else:
        first_row = group * group_m
        remaining = rows - first_row
        width = (remaining < group_m).select(remaining, fx.Int32(group_m))
        row = first_row + local % width
        column = local // width
    if serpentine:
        column = ((group % 2) != 0).select(fx.Int32(columns - 1) - column, column)
    return row, column


def _copy_valid_columns(atom, source, destination, coordinates, extent, width, first=0):
    """Guard the contiguous axis with one predicate per copy atom."""
    values = fx.size(coordinates.shape[0]).to_py_value()
    rest_rows = fx.size(coordinates.shape[1]).to_py_value()
    rest_columns = fx.size(coordinates.shape[2]).to_py_value()
    atoms = values // width
    # The leading value mode has one boolean per vector, not per BF16.
    predicate = fx.make_rmem_tensor(
        fx.make_layout(
            ((1, atoms), rest_rows, rest_columns), ((0, 1), atoms, atoms * rest_rows)
        ),
        fx.Boolean,
    )
    for z in fx.range_constexpr(rest_columns):
        for y in fx.range_constexpr(rest_rows):
            for x in fx.range_constexpr(atoms):
                coordinate = coordinates[(x * width, y, z)]
                column = fx.get_scalar(coordinate[1])
                valid = column + width <= extent
                if first:
                    valid = (column >= first) & valid
                predicate[(x, y, z)] = valid
    fx.copy(atom, source, destination, pred=predicate)


def _tail_segments(extent):
    """Decompose the suffix after the last eight-value chunk at trace time."""
    column = extent // 8 * 8
    segments = []
    for width in (4, 2, 1):
        if extent & width:
            segments.append((column, width))
            column += width
    return tuple(segments)


def _copy_tail_segments(
    segments, cache_modifier, make_thread_copy, tile, coordinates, fragment
):
    # Each narrow plan retains the wide plan's lane ownership.
    for index in fx.range_constexpr(len(segments)):
        first, width = segments[index]
        atom = fx.make_copy_atom(
            fx.rocdl.BufferCopy(16 * width, cache_modifier), fx.BFloat16
        )
        thread_copy = make_thread_copy(atom)
        source = thread_copy.partition_S(tile)
        destination = thread_copy.retile(fragment)
        thread_coordinates = thread_copy.partition_S(coordinates)
        _copy_valid_columns(
            atom, source, destination, thread_coordinates, first + width, width, first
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
    *,
    LDS_SPLITS=1,
    split_id=0,
    shared=None,
):
    WAVE_GROUPS = WAVE_GROUPS_M * WAVE_GROUPS_N
    STAGE_COPIES = LDS_BUFFERS * WAVE_GROUPS * LDS_SPLITS
    A_LDS_STRIDE, B_LDS_STRIDE = A_ROW_LAYOUT[2], B_ROW_LAYOUT[2]

    @fx.struct
    class BSharedStorage:
        b: fx.Array[
            fx.BFloat16, STAGE_COPIES * B_LDS_STRIDE * GROUP_TILE_N, 16
        ]

    @fx.struct
    class BothSharedStorage:
        a: fx.Array[
            fx.BFloat16, STAGE_COPIES * GROUP_TILE_M * A_LDS_STRIDE, 16
        ]
        b: fx.Array[
            fx.BFloat16, STAGE_COPIES * B_LDS_STRIDE * GROUP_TILE_N, 16
        ]

    @fx.struct
    class ASharedStorage:
        a: fx.Array[
            fx.BFloat16, STAGE_COPIES * GROUP_TILE_M * A_LDS_STRIDE, 16
        ]

    if shared is None and (not LEFT_IN_REGISTERS or not RIGHT_IN_REGISTERS):
        shared = fx.SharedAllocator()

    if fx.const_expr(not LEFT_IN_REGISTERS and not RIGHT_IN_REGISTERS):
        lds = shared.allocate(BothSharedStorage).peek()
    elif fx.const_expr(not LEFT_IN_REGISTERS):
        lds = shared.allocate(ASharedStorage).peek()
    elif fx.const_expr(not RIGHT_IN_REGISTERS):
        lds = shared.allocate(BSharedStorage).peek()

    def operand_view(storage, rows, row_layout):
        row_shape, row_strides, row_stride = row_layout
        group_size = rows * row_stride
        tiles = storage.view(
            fx.make_layout(
                (WAVE_GROUPS_M, WAVE_GROUPS_N, row_shape, STAGE_K),
                (WAVE_GROUPS_N * group_size, group_size, row_strides, 1),
            ),
        )
        if fx.const_expr(LDS_SPLITS > 1):
            # Each local K partition reads and writes its own complete stage slots.
            partition_offset = split_id * LDS_BUFFERS * WAVE_GROUPS * group_size
            tiles = fx.make_view(fx.get_iter(tiles) + partition_offset, tiles.layout)
        return fx.slice(tiles, (group_row, group_col, None, None))

    a_group_staging_view = a_group_global_view
    if fx.const_expr(not LEFT_IN_REGISTERS):
        a_group_staging_view = operand_view(lds.a, GROUP_TILE_M, A_ROW_LAYOUT)
    b_group_staging_view = None
    if fx.const_expr(not RIGHT_IN_REGISTERS):
        b_group_staging_view = operand_view(lds.b, GROUP_TILE_N, B_ROW_LAYOUT)
    return a_group_staging_view, b_group_staging_view


def _lds_slot(relative_tile, buffers):
    slot_index = relative_tile % buffers
    return slot_index


def _slot_view(first_view, slot, slot_stride):
    # Each slot spans all wave groups and preserves their row layouts.
    return fx.make_view(fx.get_iter(first_view) + slot * slot_stride, first_view.layout)


def _bf16_tables(scale_byte, select_bias=False):
    # The BF16 exponent field for codes 1..7 is scale plus [-1, 0, 0, 1, 1, 2, 2].
    # Code zero has zero in both byte tables. Codes 3, 5 and 7 set fraction bit 6.
    scale = scale_byte.to(fx.Uint32)
    parity = scale & 1
    high_base = scale >> 1
    odd = parity != 0
    low_first = odd.select(fx.Uint32(0xC0800000), fx.Uint32(0x40008000))
    low_last = odd.select(fx.Uint32(0xC0804000), fx.Uint32(0x4000C080))
    if select_bias:
        # Reuse the parity predicate to select both packed exponent offsets.
        # This saves VALU instructions in the selected K32 schedules.
        high_first = high_base * 0x01010100 - odd.select(fx.Uint32(0), fx.Uint32(0x100))
        high_last = high_base * 0x01010101 + odd.select(fx.Uint32(0x01010101), fx.Uint32(0x01010000))
    else:
        high_first = high_base * 0x01010100 - ((1 - parity) << 8)
        high_last = (high_base + 1) * 0x01010101 - (1 - parity) * 0x00000101
    return low_first, low_last, high_first, high_last


def _register_bf16_tables(scale_byte):
    # Correct the normal byte tables at the five exceptional scale bytes.
    # Reuse them for all words in this lane's scale slot.
    low_first, low_last, high_first, high_last = _bf16_tables(scale_byte)
    low_first = (scale_byte == 0).select(fx.Uint32(0x60402000), low_first)
    low_first = (scale_byte == 1).select(fx.Uint32(0xC0804000), low_first)
    high_first = (scale_byte == 0).select(fx.Uint32(0), high_first)
    low_last = (scale_byte == 253).select(fx.Uint32(0x80804000), low_last)
    low_last = (scale_byte == 254).select(fx.Uint32(0x80808080), low_last)
    high_last = (scale_byte == 254).select(fx.Uint32(0x7F7F7F7F), high_last)
    nan_scale = scale_byte == 255
    return (
        nan_scale.select(fx.Uint32(0xC0C0C0C0), low_first),
        nan_scale.select(fx.Uint32(0xC0C0C0C0), low_last),
        nan_scale.select(fx.Uint32(0x7F7F7F7F), high_first),
        nan_scale.select(fx.Uint32(0x7F7F7F7F), high_last),
    )


def _lookup_bf16_pairs(codes, low_first, low_last, high_first, high_last):
    selectors = codes & 0x07070707
    low_bytes = fx.Uint32(fx.rocdl.perm_b32(low_last, low_first, selectors))
    high_bytes = fx.Uint32(fx.rocdl.perm_b32(high_last, high_first, selectors))
    signed_high_bytes = high_bytes | ((codes & 0x08080808) << 4)
    # Interleave byte planes into two dwords, each containing two BF16 values.
    return (
        fx.Uint32(
            fx.rocdl.perm_b32(signed_high_bytes, low_bytes, fx.Uint32(0x05010400))
        ),
        fx.Uint32(
            fx.rocdl.perm_b32(signed_high_bytes, low_bytes, fx.Uint32(0x07030602))
        ),
    )


def _decode_edge_word(word, scale_byte):
    # Use the lesson 05 arithmetic with the prepared nibble order.
    low, high = fx.Uint32(0x03020100), fx.Uint32(0x0C080604)
    first_codes = word & 0x0F0F0F0F
    last_codes = (word >> 4) & 0x0F0F0F0F
    first_magnitudes = fx.Uint32(fx.rocdl.perm_b32(high, low, first_codes & 0x07070707))
    last_magnitudes = fx.Uint32(fx.rocdl.perm_b32(high, low, last_codes & 0x07070707))
    power = scale_byte - 128
    values = []
    for slot in fx.range_constexpr(8):
        codes, magnitudes = (
            (first_codes, first_magnitudes)
            if slot < 4
            else (last_codes, last_magnitudes)
        )
        shift = 8 * (slot % 4)
        code = (codes >> shift) & 15
        doubled = ((magnitudes >> shift) & 255).to(fx.Float32)
        value = ((code & 8) != 0).select(-doubled, doubled)
        scaled = fx.Float32(
            llvm.intr_ldexp(fx.Float32.ir_type, value.ir_value(), power.ir_value())
        )
        scaled = (scale_byte == 255).select(fx.Float32(float("nan")), scaled)
        values.append(scaled.to(fx.BFloat16))
    return tuple(values)


def _decode_bf16_word(split_word, tables):
    first = _lookup_bf16_pairs(split_word, *tables)
    last = _lookup_bf16_pairs(split_word >> 4, *tables)
    return Vector.from_elements([*first, *last], fx.Uint32).bitcast(fx.BFloat16)


def _decode_mxfp4_word(split_word, scale_byte, destination):
    normal_scale = (scale_byte >= 2) & (scale_byte <= 252)
    decode = scf.IfOp(normal_scale.ir_value(), [], has_else=True)
    with ir.InsertionPoint(decode.then_block):
        destination.store(_decode_bf16_word(split_word, _bf16_tables(scale_byte)))
        scf.yield_([])
    with ir.InsertionPoint(decode.else_block):
        values = _decode_edge_word(split_word, scale_byte)
        for value_id in fx.range_constexpr(8):
            destination[value_id] = values[value_id]
        scf.yield_([])


def _create_staging_views_linear(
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

    def operand_view(storage, rows, row_layout):
        row_shape, row_strides, row_stride = row_layout
        group_size = rows * row_stride
        tiles = storage.view(
            fx.make_layout(
                (WAVE_GROUPS_M, WAVE_GROUPS_N, row_shape, STAGE_K),
                (WAVE_GROUPS_N * group_size, group_size, row_strides, 1),
            ),
        )
        return fx.slice(tiles, (group_row, group_col, None, None))

    a_group_staging_view = a_group_global_view
    if fx.const_expr(not LEFT_IN_REGISTERS):
        a_group_staging_view = operand_view(lds.a, GROUP_TILE_M, A_ROW_LAYOUT)
    b_group_staging_view = None
    if fx.const_expr(not RIGHT_IN_REGISTERS):
        b_group_staging_view = operand_view(lds.b, GROUP_TILE_N, B_ROW_LAYOUT)
    return a_group_staging_view, b_group_staging_view


def _decode_mxfp4_word_with_tables(split_word, scale_byte, destination, tables):
    normal_scale = (scale_byte >= 2) & (scale_byte <= 252)
    decode = scf.IfOp(normal_scale.ir_value(), [], has_else=True)
    with ir.InsertionPoint(decode.then_block):
        destination.store(_decode_bf16_word(split_word, tables))
        scf.yield_([])
    with ir.InsertionPoint(decode.else_block):
        values = _decode_edge_word(split_word, scale_byte)
        for value_id in fx.range_constexpr(8):
            destination[value_id] = values[value_id]
        scf.yield_([])


def reduce_tiny_m_partials(
    c, partials, counters, group, split_id, lane, rows, tile_n, splits, store_output
):
    """Reduce split-K partials for the live rows of a small WMMA tile."""
    # For a wave32 WMMA fragment, a lane owns one column and either the
    # even or odd rows. Each additional N tile has eight row slots.
    slots = (rows + 1) // 2
    lanes = 16 if rows == 1 else 32
    columns = tile_n // 16
    tile_values = columns * slots * lanes

    def reduce():
        group_offset = group * splits * tile_values
        for column in fx.range_constexpr(columns):
            for slot in fx.range_constexpr(slots):
                offset = group_offset + split_id * tile_values + (column * slots + slot) * lanes + lane
                value = fx.make_view(fx.get_iter(partials) + offset, fx.make_layout(1, 1))
                value[0] = c[column * 8 + slot]

        counter = fx.get_iter(counters) + group * 32 + lane
        arrived = fx.atomic_add(
            counter, 1, ordering=fx.AtomicOrdering.AcqRel, syncscope=fx.rocdl.SyncScope.Agent
        )
        final = scf.IfOp((arrived == splits - 1).ir_value(), [], has_else=False)
        with ir.InsertionPoint(final.then_block):
            c.fill(0)
            for part in fx.range_constexpr(splits):
                for column in fx.range_constexpr(columns):
                    for slot in fx.range_constexpr(slots):
                        offset = group_offset + part * tile_values + (column * slots + slot) * lanes + lane
                        value = fx.make_view(fx.get_iter(partials) + offset, fx.make_layout(1, 1))
                        reg = column * 8 + slot
                        c[reg] = c[reg] + value[0]
            store_output()
            fx.generic_store(
                counter, fx.Int32(0), memory_order=fx.AtomicOrdering.Release,
                syncscope=fx.rocdl.SyncScope.Agent,
            )
            scf.yield_([])

    if rows == 1:
        active = scf.IfOp((lane < 16).ir_value(), [], has_else=False)
        with ir.InsertionPoint(active.then_block):
            reduce()
            scf.yield_([])
    else:
        reduce()
