# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250 pack of bf16 queries into the 640-byte records of the fp8_k3_mla_640 cache.

A record holds 512 NoPE and 64 RoPE values in fp8 (E4M3), the scale (UE8M0) of every
64 values, each written twice, and zeros.

A block is one wave with 4 records of its own: no LDS, no barrier, no loop. It loads
everything first: 8 rows of 512 B (NoPE, 8 lanes hold a group of 64 values), then the 4
RoPE parts (8 lanes a record). Stores are whole 128-byte lines and non-temporal.

The scale is the exponent of the largest magnitude, rounded up from 1.75 on, minus 8.
Magnitudes are compared as integers. The slow path for NaN, inf and what is close to the
largest bf16 value gives the bytes of ``_k3_mla_640_pack_kernel``.
"""

from functools import reduce

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import rocdl as raw_rocdl
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T

from ..comm.transport import _buffer_load, _buffer_ptr, _buffer_store, _global_ptr
from ..gfx1250_ops import dpp8_sel, mov_dpp8, other_half, row_xor, unlikely
from ..tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
)

NOPE, ROPE, RECORD = 512, 64, 640
RECORDS_PER_BLOCK = 4
# Bytes of LDS that a block asks for and does not use. They limit the waves of a
# compute unit: more of them would only wait for memory.
OCCUPANCY_LDS_BYTES = 11000

_WAVE = 32
_NONTEMPORAL = 1
_EVEN_LANES = dpp8_sel(0, 2, 4, 6, 0, 2, 4, 6)
_ODD_LANES = dpp8_sel(1, 3, 5, 7, 1, 3, 5, 7)
_INF = 0x7F80
# 1.75 * 2**127: from here on the scale leaves its range.
_ODD = 0x7F60


def _store(buf, at, offset, words):
    """Store *words* at word *at* plus *offset* bytes, the same for all lanes."""
    _buffer_store(buf, at, words, _NONTEMPORAL, soffset=fx.Int32(offset // 4))


def _group_max(value):
    """Largest *value* of the 8 lanes that hold a group."""
    for mask in (1, 2, 4):
        value = fx.max(value, fx.Uint32(row_xor(value, mask)))
    return value


def _largest(values):
    """Largest magnitude of a group, as bf16 bits. A NaN is the largest."""
    mags = (values & fx.Int32(0x7FFF7FFF)).bitcast(fx.Uint16)
    mags = fx.max(mags[0:4], mags[4:8])
    mags = fx.max(mags[0:2], mags[2:4])
    pair = mags.bitcast(fx.Uint32)[0]
    return _group_max(fx.max(pair & fx.Uint32(0xFFFF), pair >> fx.Uint32(16)))


def _scale_of(largest):
    """UE8M0 scale of a group."""
    exponent = (largest + fx.Uint32(0x20)) >> fx.Uint32(7)
    return fx.max(exponent, fx.Uint32(8)) - fx.Uint32(8)


def _to_fp8(values, scale):
    """The 8 bf16 *values* over ``2**(scale - 127)`` in fp8."""
    # FlyDSL has no typed form of the packed conversion.
    return fx.Vector(
        raw_rocdl.cvt_scalef32_pk8_fp8_bf16(
            T.vec(2, T.i32),
            values.bitcast(fx.BFloat16).ir_value(),
            (scale << fx.Uint32(23)).bitcast(fx.Float32).ir_value(),
        )
    )


def _pack_group(values):
    """(largest magnitude, scale, fp8) of a group of finite values."""
    largest = _largest(values)
    scale = _scale_of(largest)
    return largest, scale, _to_fp8(values, scale)


def _pack_odd_group(values):
    """(scale, fp8) of a group that may hold NaN, inf or a value from ``_ODD`` on.

    A NaN does not count for the scale. NaN and inf give 0xFF, and with the largest
    scale all finite values give signed zeros.
    """
    zero = fx.Uint32(0)
    largest, some = zero, zero
    special = [zero, zero]
    for i in range(8):
        value = fx.Uint32(values[i // 2]) >> fx.Uint32(16 * (i % 2))
        mag = value & fx.Uint32(0x7FFF)
        is_nan = mag > fx.Uint32(_INF)
        largest = fx.max(largest, is_nan.select(zero, mag))
        some = is_nan.select(some, fx.Uint32(1))
        sign = (value >> fx.Uint32(8)) & fx.Uint32(0x80)
        byte = (mag >= fx.Uint32(_INF)).select(fx.Uint32(0xFF), sign)
        special[i // 4] = special[i // 4] | (byte << fx.Uint32(8 * (i % 4)))
    largest, some = _group_max(largest), _group_max(some)
    big = (some == zero) | (largest >= fx.Uint32(_ODD))
    scale = big.select(fx.Uint32(254), _scale_of(largest))
    fp8 = _to_fp8(values, scale)
    words = [big.select(fx.Int32(special[h]), fp8[h]) for h in range(2)]
    return scale, fx.Vector.from_elements(words, fx.Int32)


def _last_lines(lane, scales, rope_fp8):
    """The last 128 bytes of the 4 records, 16 bytes a lane: RoPE in lanes 0 to 3 of a
    record's 8, the NoPE scales in lane 4, the RoPE scale in lane 5, then zeros."""
    zero, twice = fx.Int32(0), fx.Uint32(0x0101)
    in_group = lane & fx.Int32(7)
    has_rope = in_group < fx.Int32(4)
    words = [
        has_rope.select(mov_dpp8(rope_fp8[h], lanes), zero)
        for lanes in (_EVEN_LANES, _ODD_LANES)
        for h in range(2)
    ]
    words[0] = (in_group == fx.Int32(5)).select(fx.Int32(scales[-1] * twice), words[0])
    # Every 8 lanes know the scale of one NoPE group out of four.
    shifted = ((lane & fx.Int32(8)) == zero).select(twice, fx.Uint32(0x01010000))
    for i, scale in enumerate(scales[:-1]):
        record, half = i // 2, i % 2
        pair = scale * shifted
        pair = fx.Int32(pair) | row_xor(pair, 8)
        pairs = [pair, other_half(pair)]
        if record >= RECORDS_PER_BLOCK // 2:
            pairs.reverse()
        mine = lane == fx.Int32(record * 8 + 4)
        for j, p in enumerate(pairs):
            at = 2 * half + j
            words[at] = mine.select(p, words[at])
    return fx.Vector.from_elements(words, fx.Int32)


@ASTRewriter.transform
def pack_records(lane, groups):
    """(fp8 of the 8 NoPE rows, 8 bytes a lane each; the last 128 bytes of the 4 records)
    of what a wave has loaded: 8 rows of NoPE, then the RoPE parts."""
    packed = [_pack_group(v) for v in groups]
    top = reduce(fx.max, [largest for largest, _, _ in packed])
    scales = [scale for _, scale, _ in packed]
    fp8 = [v for _, _, v in packed]
    # FlyDSL has no typed ballot.
    odd = fx.Int32(rocdl.ballot(T.i32, top >= fx.Uint32(_ODD)))
    if unlikely(odd != fx.Int32(0)):
        again = [_pack_odd_group(v) for v in groups]
        scales = [scale for scale, _ in again]
        fp8 = [v for _, v in again]
    return fp8[:-1], _last_lines(lane, scales, fp8[-1])


def make_k3_mla_640_q_pack_kernel():
    """Launcher ``(nope, rope, out, rope_stride, records, blocks, stream)``: addresses,
    the bytes from one RoPE part to the next, the numbers of records and of blocks."""
    name = "k3_mla_640_q_pack"

    @flyc.kernel(name=name, known_block_size=[_WAVE, 1, 1])
    def q_pack(
        nope_ptr: fx.Int64,
        rope_ptr: fx.Int64,
        out_ptr: fx.Int64,
        rope_stride: fx.Int64,
        records: fx.Int32,
    ):
        lane = fx.thread_idx.x
        first = fx.block_idx.x * fx.Int32(RECORDS_PER_BLOCK)
        here = fx.min(records - first, fx.Int32(RECORDS_PER_BLOCK))
        record, in_group = lane >> fx.Int32(3), lane & fx.Int32(7)

        # The descriptors end with the last record: what is behind it reads as 0 and is
        # not stored.
        nope = _buffer_ptr(
            nope_ptr + fx.Int64(first) * fx.Int64(NOPE * 2),
            T.i32,
            16,
            here * fx.Int32(NOPE * 2),
        )
        out = _buffer_ptr(
            out_ptr + fx.Int64(first) * fx.Int64(RECORD),
            T.i32,
            16,
            here * fx.Int32(RECORD),
        )
        groups = [
            _buffer_load(
                nope,
                lane * fx.Int32(4) + fx.Int32(i * NOPE // 4),
                4,
                fx.Int32,
                _NONTEMPORAL,
            )
            for i in range(2 * RECORDS_PER_BLOCK)
        ]
        rope_at = rope_ptr + fx.Int64(first) * rope_stride
        rope_at = rope_at + fx.Int64(in_group * fx.Int32(16))
        rope_at = rope_at + fx.Int64(fx.min(record, here - fx.Int32(1))) * rope_stride
        groups.append(fx.generic_load(_global_ptr(rope_at, T.i32, 4), count=4))
        rocdl.sched_barrier(0)

        fp8, last_lines = pack_records(lane, groups)
        for i in range_constexpr(2 * RECORDS_PER_BLOCK):
            at = lane * fx.Int32(2) + fx.Int32((i % 2) * (NOPE // 8))
            _store(out, at, (i // 2) * RECORD, fp8[i])
        at = record * fx.Int32(RECORD // 4) + in_group * fx.Int32(4)
        _store(out, at, NOPE, last_lines)

    @flyc.jit
    def launch_q_pack(
        nope_ptr: fx.Int64,
        rope_ptr: fx.Int64,
        out_ptr: fx.Int64,
        rope_stride: fx.Int64,
        records: fx.Int32,
        blocks: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        q_pack(nope_ptr, rope_ptr, out_ptr, rope_stride, records).launch(
            grid=(blocks, 1, 1),
            block=(_WAVE, 1, 1),
            smem=OCCUPANCY_LDS_BYTES,
            stream=stream,
        )

    launch_q_pack.func.__name__ = f"launch_{name}"
    launch_q_pack.compile_hints["llvm_options"] = {
        "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
        "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
    }
    return launch_q_pack
