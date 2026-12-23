# SPDX-License-Identifier: MIT

"""gfx1151 MXFP4 GPU source from FlyDSL layout notes lesson 07 (6d29920)."""

from dataclasses import dataclass, replace
from math import lcm
from typing import Literal, get_args

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm, scf
from flydsl.expr.typing import Vector

MX_BLOCK_K = 32
# A negative constexpr requests the row extent from the input tensor descriptor.
RUNTIME_M = -1


LDSMode = Literal["padding", "swizzle", "xor_a", "xor_b"]
MAX_LDS_BYTES = 64 * 1024


def _check_shape(shape):
    if len(shape) != 3 or any(value <= 0 for value in shape):
        raise ValueError("Shape must contain positive M,N,K")
    k = shape[2]
    assert k % 32 == 0, "MXFP4 requires K divisible by 32"


@dataclass(frozen=True)
class Rdna3Mxfp4W4a16WmmaBaseConfig:
    group_tile_m: int = 16
    group_tile_n: int = 64
    stage_k: int = 64
    waves_per_group_m: int = 1
    waves_per_group_n: int = 2
    traversal_group_m: int = 1
    split_k: int = 4
    k_unroll: int = 8
    right_cache_modifier: int = 2
    left_in_registers: bool = True
    lds_mode: LDSMode = "padding"
    lds_buffers: int = 1
    split_m_tail: bool = False

    # Fixed for Pipeline. General exposes these as schedule fields.
    wave_groups_n = 1
    split_k_mode = "global"
    right_in_registers = False
    right_cache_hot_stages = 0

    def _operand_stride(self, operand):
        # XOR permutes vectors within a row and needs no padding.
        return self.stage_k if self.lds_mode == f"xor_{operand}" else self.stage_k + 8

    def lds_rows(self, rows, operand):
        stride = self._operand_stride(operand)
        if self.lds_mode != "padding" and stride != self.stage_k:
            # Exchange logical row bits 0 and 2 in physical LDS.
            return (
                (2, 2, 2, rows // 8),
                (4 * stride, 2 * stride, stride, 8 * stride),
                stride,
            )
        return rows, stride, stride

    @property
    def compute_threads(self):
        return 32 * self.waves_per_group_m * self.waves_per_group_n

    @property
    def threads(self):
        return self.compute_threads * self.wave_groups_n

    @property
    def lds_bytes(self):
        a_words = 0 if self.left_in_registers else self.group_tile_m * self._operand_stride("a")
        b_words = 0 if self.right_in_registers else self.group_tile_n * self._operand_stride("b")
        staging = 2 * self.lds_buffers * self.wave_groups_n * (a_words + b_words)
        if self.split_k_mode == "workgroup":
            partials = 4 * (self.split_k - 1) * self.group_tile_m * self.group_tile_n * self.wave_groups_n
            return staging * self.split_k + partials
        return staging

    def _validate_variant(self, shape):
        raise NotImplementedError

    def validate(self, shape):
        _check_shape(shape)
        m, _, k = shape
        bm, bn, bk = self.group_tile_m, self.group_tile_n, self.stage_k
        if any(value <= 0 for value in (bm, bn, bk)):
            raise ValueError("Group tile dimensions and stage_k must be positive")
        # The basic two- and four-way reductions also handle empty K tails.
        allowed_splits = range(1, min(32, (k + bk - 1) // bk) + 1)
        if self.split_k not in (2, 4) and self.split_k not in allowed_splits:
            raise ValueError(f"split_k for {shape} exceeds the supported reduction range")
        allowed_threads = range(32, 257, 32)
        if (
            self.waves_per_group_m < 1
            or self.waves_per_group_n < 1
            or self.threads not in allowed_threads
        ):
            raise ValueError("Unsupported wave32 workgroup size")
        if (
            bm % (16 * self.waves_per_group_m)
            or bn % (16 * self.waves_per_group_n)
            or bk % 16
        ):
            raise ValueError(
                "Group tile and stage_k must contain whole WMMA tiles and K fragments"
            )
        if self.k_unroll not in (1, 2, 4, 8, 16):
            raise ValueError("k_unroll must be 1, 2, 4, 8, or 16")
        if self.lds_mode not in get_args(LDSMode):
            raise ValueError(f"lds_mode must be one of {get_args(LDSMode)}")
        if type(self.lds_buffers) is not int or self.lds_buffers not in (1, 2):
            raise ValueError("lds_buffers must be 1 or 2")
        if self.right_cache_modifier not in range(8):
            raise ValueError("gfx11 cache modifiers must fit three bits")
        if not self.left_in_registers:
            chunks = bk // 8
            if self.compute_threads % chunks or bm % (self.compute_threads // chunks):
                raise ValueError(
                    "A staging threads must cover whole rows of eight-BF16 chunks"
                )
        if not self.right_in_registers and (bn * bk // 8) % self.compute_threads:
            raise ValueError("B staging threads must own complete eight-weight words")
        if self.traversal_group_m < 1:
            raise ValueError("traversal_group_m must be positive")
        self._validate_variant(shape)
        if self.lds_bytes > MAX_LDS_BYTES:
            raise ValueError("LDS allocation exceeds the 64 KiB limit")
        if type(self.split_m_tail) is not bool:
            raise ValueError("split_m_tail must be a boolean")
        if self.split_m_tail and _smaller_m_tail(self, m) is None:
            raise ValueError("The schedule has no smaller aligned M tail")
        return self


def _m_tile_quantum(config):
    quantum = 16 * config.waves_per_group_m
    if not config.left_in_registers:
        quantum = lcm(quantum, config.compute_threads // (config.stage_k // 8))
    return quantum


def _smaller_m_tail(config, m):
    block_m = config.group_tile_m
    remainder = m % block_m
    if config.split_k != 1 or m <= block_m or remainder == 0:
        return None
    quantum = _m_tile_quantum(config)
    smaller_tile = _ceildiv(remainder, quantum) * quantum
    if smaller_tile >= config.group_tile_m:
        return None
    return m - remainder, replace(config, group_tile_m=smaller_tile, split_m_tail=False)


def _ceildiv(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _word_coordinates(word, tile_n):
    local_channel = word % tile_n
    word_in_row = word // tile_n
    return local_channel, word_in_row


def _row_extent(a, m):
    return fx.Int32(fx.get_scalar(a.shape[0])) if m == RUNTIME_M else m


def _runtime_m_output_tile(tile, rows, columns, group_m):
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
    return row, column


def _copy_valid_columns(atom, source, destination, coordinates, extent, width):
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
                predicate[(x, y, z)] = valid
    fx.copy(atom, source, destination, pred=predicate)


def _make_b_loaders(b_packed_buffer, b_scales_buffer, output_group_col, n, k, config):
    """Build word and scale loads with the same channel mapping and N-tail guard."""
    GROUP_TILE_N = config.group_tile_n
    HAS_N_TAIL = n % (GROUP_TILE_N * config.wave_groups_n) != 0
    b_thread_layout = fx.make_layout((GROUP_TILE_N, 1), (1, 0))
    b_packed_load = fx.make_copy_atom(
        fx.rocdl.BufferCopy32b(config.right_cache_modifier), fx.Uint8
    )
    packed_value_layout = fx.make_layout((1, 4), (1, 1))
    packed_copy_tile, packed_copy_tv = fx.make_layout_tv(
        b_thread_layout, packed_value_layout
    )
    b_packed_copy = fx.make_tiled_copy(b_packed_load, packed_copy_tv, packed_copy_tile)
    b_scale_load = fx.make_copy_atom(
        fx.rocdl.BufferCopy8b(config.right_cache_modifier), fx.Uint8
    )
    scale_value_layout = fx.make_layout((1, 1), (1, 1))
    scale_copy_tile, scale_copy_tv = fx.make_layout_tv(
        b_thread_layout, scale_value_layout
    )
    b_scale_copy = fx.make_tiled_copy(b_scale_load, scale_copy_tv, scale_copy_tile)
    if fx.const_expr(config.right_cache_hot_stages):
        b_packed_hot_load = fx.make_copy_atom(fx.rocdl.BufferCopy32b(2), fx.Uint8)
        b_scale_hot_load = fx.make_copy_atom(fx.rocdl.BufferCopy8b(2), fx.Uint8)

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

    return load_b_packed_word, load_b_scale


def _create_staging_views(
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
    *,
    LDS_SPLITS=1,
    split_id=0,
    shared=None,
):
    STAGE_COPIES = LDS_BUFFERS * WAVE_GROUPS_N * LDS_SPLITS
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
                (WAVE_GROUPS_N, row_shape, STAGE_K),
                (group_size, row_strides, 1),
            ),
        )
        if fx.const_expr(LDS_SPLITS > 1):
            # Each local K partition reads and writes its own complete stage slots.
            partition_offset = split_id * LDS_BUFFERS * WAVE_GROUPS_N * group_size
            tiles = fx.make_view(fx.get_iter(tiles) + partition_offset, tiles.layout)
        return fx.slice(tiles, (group_col, None, None))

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


def _decode_mxfp4_word(split_word, scale_byte, destination, tables=None):
    normal_scale = (scale_byte >= 2) & (scale_byte <= 252)
    decode = scf.IfOp(normal_scale.ir_value(), [], has_else=True)
    with ir.InsertionPoint(decode.then_block):
        if tables is None:
            tables = _bf16_tables(scale_byte)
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


def _store_output(
    c_accum, c_group_view, mma, thread_id_in_wave_group, n, config,
    c_coordinate_tiles, block_row, block_col, group_col, output_group_col,
):
    """Convert a WMMA fragment to BF16 and guard the last column tile."""
    GROUP_TILE_M = config.group_tile_m
    GROUP_TILE_N = config.group_tile_n
    ACCUMULATOR_VALUES = fx.size(c_accum.shape).to_py_value()
    c_registers = fx.make_rmem_tensor(c_accum.layout, fx.BFloat16)
    for slot in fx.range_constexpr(ACCUMULATOR_VALUES):
        c_registers[slot] = c_accum[slot].to(fx.BFloat16)
    gmem_store_16b = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), fx.BFloat16)
    reg2gmem_copy_plan = fx.make_tiled_copy_C(gmem_store_16b, mma)
    reg2gmem_thread_copy = reg2gmem_copy_plan.get_slice(thread_id_in_wave_group)
    reg2gmem_source = reg2gmem_thread_copy.retile(c_registers)
    reg2gmem_dest = reg2gmem_thread_copy.partition_D(c_group_view)
    if c_coordinate_tiles is not None:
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


def _reduce_split_k(
    c_accum, partials, counters, flat_group_id, split_id, thread_id_in_wave_group,
    config, store_output, stagger_a=False,
):
    """Publish FP32 partials and let the last arriving peer store the sum."""
    SPLIT_K = config.split_k
    THREADS_PER_GROUP = config.compute_threads
    ACCUMULATOR_VALUES = fx.size(c_accum.shape).to_py_value()
    # Publish each thread's FP32 slots to the group's distinct split plane.
    tile_values = config.group_tile_m * config.group_tile_n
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
        if fx.const_expr(stagger_a and SPLIT_K == 2 and ACCUMULATOR_VALUES == 128):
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
