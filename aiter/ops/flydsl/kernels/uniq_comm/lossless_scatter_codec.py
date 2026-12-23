# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Lossless BF16 blocks: 12-bit codes, exact raw fallback and SYS TDM output."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr

from aiter.ops.flydsl.kernels import communication_ops_utils as comm
from aiter.ops.flydsl.kernels.tensor_shim import buf_base_i64
from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_load as load
from aiter.ops.flydsl.kernels.tensor_shim import ptr_buf_tensor as view


@flyc.jit
def encode_block(
    values: fx.Vector,
    data: fx.Pointer,
    metadata: fx.Pointer,
    row: fx.Int32,
    block: fx.Int32,
    lane: fx.Int32,
    hidden: fx.Constexpr[int],
    tile_m: fx.Constexpr[int],
    force_raw: fx.Int32,
    fixed_exponent: fx.Constexpr[int] = 0,
):
    """One complete wave encodes its exact 256-element ordered BF16 partial."""
    packed = values.bitcast(fx.Int32)
    bits = [None for _ in range_constexpr(8)]
    exponents = [None for _ in range_constexpr(8)]
    for element in range_constexpr(8):
        bits[element] = (packed[element // 2] >> (16 * (element % 2))) & 65535
        exponents[element] = (bits[element] >> 7) & 255
    zero_seen = fx.Boolean(False)
    for element in range_constexpr(8):
        zero_seen = zero_seen | ((bits[element] & 32767) == 0)
    has_zero = fx.rocdl.ballot(fx.Int32.ir_type, zero_seen) != 0
    maximum = fx.Int32(0)
    bad = fx.Boolean(False)
    if force_raw == 0:
        if const_expr(fixed_exponent == 0):
            for element in range_constexpr(8):
                maximum = fx.max(maximum, exponents[element])
            for distance in range_constexpr(5):
                maximum = fx.max(
                    maximum, fx.gpu.shuffle_xor(maximum, 1 << distance, 32)
                )
            maximum = comm.wave_uniform_i32(maximum)
        else:
            maximum = fx.Int32(fixed_exponent)
        for element in range_constexpr(8):
            nonzero = (bits[element] & 32767) != 0
            bad = bad | (exponents[element] == 255)
            bad = bad | ((exponents[element] == 0) & nonzero)
            bad = bad | ((maximum - exponents[element] > 14) & nonzero)
            if const_expr(fixed_exponent > 0):
                bad = bad | ((exponents[element] > maximum) & nonzero)
    raw = (force_raw != 0) | (fx.rocdl.ballot(fx.Int32.ir_type, bad) != 0)
    ptype = fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Shared, 4)
    data32 = fx.recast_iter(ptype, data)
    row_words = row * (hidden * 3 // 8)
    tail_words = tile_m * (hidden * 3 // 8) + row * (hidden // 8)
    prefix = row_words + block * 96
    if raw:
        position = (lane < 24).select(
            prefix + lane * 4, tail_words + block * 32 + (lane - 24) * 4
        )
        fx.generic_store(data32 + position, packed)
    else:
        mantissas = [None for _ in range_constexpr(8)]
        deltas = [None for _ in range_constexpr(8)]
        for element in range_constexpr(8):
            zero = (bits[element] & 32767) == 0
            deltas[element] = (
                zero.select(fx.Int32(15), maximum - exponents[element]) & 15
            )
            mantissas[element] = (bits[element] & 127) | ((bits[element] >> 8) & 128)
        words = fx.Vector.from_elements(
            [
                mantissas[0]
                | (mantissas[1] << 8)
                | (mantissas[2] << 16)
                | (mantissas[3] << 24),
                mantissas[4]
                | (mantissas[5] << 8)
                | (mantissas[6] << 16)
                | (mantissas[7] << 24),
                deltas[0]
                | (deltas[1] << 4)
                | (deltas[2] << 8)
                | (deltas[3] << 12)
                | (deltas[4] << 16)
                | (deltas[5] << 20)
                | (deltas[6] << 24)
                | (deltas[7] << 28),
            ],
            fx.Int32,
        )
        # Each lane owns one dword in each plane. The final producer
        # DSCnt0/WG barrier covers all three independent DS stores.
        # Three 128-byte planes keep each wave's word stores contiguous.
        for plane in range_constexpr(3):
            fx.generic_store(data32 + prefix + plane * 32 + lane, words[plane])
    if lane == 0:
        code = (
            maximum
            | raw.select(fx.Int32(256), fx.Int32(0))
            | has_zero.select(fx.Int32(1024), fx.Int32(0))
        )
        fx.generic_store(metadata + row * 32 + block, code)


@flyc.jit
def store_codec_prefix(
    lds: fx.Pointer,
    remote: fx.Int64,
    source_row: fx.Int32,
    token: fx.Int32,
    hidden: fx.Constexpr[int],
    rows: fx.Constexpr[int],
):
    """The 7.5-KiB prefixes are contiguous; each physical row keeps its 10-KiB slot."""
    width = hidden * 3 // 4
    tile = (rows, width)
    ptype = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Global, 16)
    plane = fx.make_view(
        fx.inttoptr(ptype, remote + fx.Int64(token) * hidden * 2),
        fx.make_layout(tile, (hidden, 1)),
    )
    # Prefix rows are packed in LDS. TDM store does not de-pad LDS, so the
    # raw-tail area follows all prefixes rather than padding each source row.
    box = (lds + source_row * width).view(
        fx.make_layout((tile, 1), ((width, 1), rows * width))
    )
    atom, coordinates = fx.rocdl.cdna5.make_tiled_tdm_atom(
        fx.rocdl.TensorStore(cache_modifier=31),
        plane,
        fx.make_layout(tile, (width, 1)),
        tile,
        num_warps=1,
    )
    source, target = fx.rocdl.cdna5.tdm_partition(
        atom,
        fx.Int32(0),
        fx.make_layout(1, 1),
        box,
        fx.zipped_divide(coordinates, tile)[None, (fx.Int32(0), None)],
    )
    fx.copy(atom, source[None, 0], target[None, 0])


@flyc.jit
def store_codec_metadata(
    lds: fx.Pointer, remote: fx.Int64, token: fx.Int32, rows: fx.Constexpr[int]
):
    tile = (rows, 32)
    ptype = fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 16)
    plane = fx.make_view(
        fx.inttoptr(ptype, remote + fx.Int64(token) * 128),
        fx.make_layout(tile, (32, 1)),
    )
    box = lds.view(fx.make_layout((tile, 1), ((32, 1), rows * 32)))
    atom, coordinates = fx.rocdl.cdna5.make_tiled_tdm_atom(
        fx.rocdl.TensorStore(cache_modifier=31),
        plane,
        fx.make_layout(tile, (32, 1)),
        tile,
        num_warps=1,
    )
    source, target = fx.rocdl.cdna5.tdm_partition(
        atom,
        fx.Int32(0),
        fx.make_layout(1, 1),
        box,
        fx.zipped_divide(coordinates, tile)[None, (fx.Int32(0), None)],
    )
    fx.copy(atom, source[None, 0], target[None, 0])


def packed_sub_u16(first, second):
    # Typed Vector[2, Uint16] subtraction scalarizes in FlyDSL 0.5.0 (audited
    # 13 consumer ELFs, zero V_PK_SUB_U16). CDNA5 ISA 15.10 p429 specifies this
    # exact two-half operation with no carry/borrow between the halves.
    return fx.Int32(
        llvm.inline_asm(
            fx.Int32.ir_type,
            [first.ir_value(), second.ir_value()],
            "v_pk_sub_u16 $0, $1, $2",
            "=v,s,v",
            has_side_effects=False,
        )
    )


@flyc.jit
def decode_block(
    source: fx.Pointer,
    metadata: fx.Pointer,
    peer: fx.Constexpr[int],
    token: fx.Int32,
    block: fx.Int32,
    lane: fx.Int32,
    tokens: fx.Constexpr[int],
    hidden: fx.Constexpr[int],
    decoder_mode: fx.Constexpr[int],
    fixed_exponent: fx.Constexpr[int] = 0,
):
    row = fx.Int32(peer * tokens) + token
    code = comm.wave_uniform_i32(fx.Int32(load(view(metadata), row * 32 + block)))
    maximum = fx.Int32(fixed_exponent) if const_expr(fixed_exponent > 0) else code & 255
    base = buf_base_i64(source) + fx.Int64(row) * hidden * 2
    ptype = fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 4)
    pointer = fx.inttoptr(ptype, base)
    result = fx.Vector.filled(4, 0, fx.Int32)
    if (code & 512) == 0:
        if (code & 256) != 0:
            position = (lane < 24).select(
                block * 96 + lane * 4, hidden * 3 // 8 + block * 32 + (lane - 24) * 4
            )
            result = fx.generic_load(pointer + position, count=4, nontemporal=True)
        else:
            # Dense scalar loads cover exactly one 128-byte word plane each.
            words = fx.Vector.from_elements(
                [
                    fx.generic_load(
                        pointer + block * 96 + plane * 32 + lane, nontemporal=True
                    )
                    for plane in range_constexpr(3)
                ],
                fx.Int32,
            )
            decoded = [None for _ in range_constexpr(4)]
            for pair in range_constexpr(4):
                # CDNA5 ISA 15.14: selectors 8..11 replicate input-byte
                # signs. The shifted high source supplies each even sign
                # byte; one mask produces both BF16 sign/mantissa fields.
                selector = 0x08010A00 if const_expr(pair % 2 == 0) else 0x09030B02
                mantissa = fx.Int32(
                    fx.rocdl.perm_b32(
                        words[pair // 2] << 8, words[pair // 2], fx.Int32(selector)
                    )
                )
                bits = mantissa & fx.Int32(-2139127681)  # 0x807F807F
                delta = (words[2] >> (pair * 8)) & 255
                low, high = delta & 15, delta >> 4
                exponent = fx.Int32(0)
                if (code & 1024) == 0:
                    # Both values are normal and their deltas are smaller than
                    # maximum. The low half cannot borrow from the high half.
                    exponent = maximum * 8388736 - ((low << 7) | (high << 23))
                else:
                    exponent = packed_sub_u16(maximum * 65537, low | (high << 16)) << 7
                    exponent = (low == 15).select(fx.Int32(0), exponent & 32640) | (
                        high == 15
                    ).select(fx.Int32(0), exponent & 2139095040)
                decoded[pair] = bits | exponent
            result = fx.Vector.from_elements(decoded, fx.Int32)
    return result


@flyc.jit
def store_local_raw_tail(
    lds: fx.Pointer,
    remote: fx.Int64,
    source_row: fx.Int32,
    token: fx.Int32,
    hidden: fx.Constexpr[int],
    tile_m: fx.Constexpr[int],
    rows: fx.Constexpr[int],
):
    """All local raw tails form one contiguous, private LDS region per row."""
    width = hidden // 4
    tile = (rows, width)
    ptype = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Global, 16)
    plane = fx.make_view(
        fx.inttoptr(ptype, remote + fx.Int64(token) * hidden * 2 + hidden * 3 // 2),
        fx.make_layout(tile, (hidden, 1)),
    )
    first = tile_m * hidden * 3 // 4 + source_row * width
    box = (lds + first).view(fx.make_layout((tile, 1), ((width, 1), rows * width)))
    atom, coordinates = fx.rocdl.cdna5.make_tiled_tdm_atom(
        fx.rocdl.TensorStore(cache_modifier=31),
        plane,
        fx.make_layout(tile, (width, 1)),
        tile,
        num_warps=1,
    )
    source, target = fx.rocdl.cdna5.tdm_partition(
        atom,
        fx.Int32(0),
        fx.make_layout(1, 1),
        box,
        fx.zipped_divide(coordinates, tile)[None, (fx.Int32(0), None)],
    )
    fx.copy(atom, source[None, 0], target[None, 0])
