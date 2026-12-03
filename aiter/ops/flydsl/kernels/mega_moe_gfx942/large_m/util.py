# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Device helpers of large_M's GEMM tasks and the loader of a8w4's fd2 W."""

import flydsl.expr as fx

# IR types and the dialect of BufferTensor.load's raw buffer load (it says why it is raw).
from flydsl._mlir import ir
from flydsl._mlir.dialects import rocdl
from flydsl.expr import range_constexpr

# As fx.Tensor's own __getitem__ / load: the IR source locations of BufferTensor's.
from flydsl.expr.meta import dsl_loc_tracing
from flydsl.expr.rocdl.enum import TargetAddressSpace
from flydsl.expr.typing import T, is_target_address_space
from flydsl.expr.typing import Vector as Vec

from ..cvt import _channel_factor, _fp4x8_to_fp8x8_fast, _fp8_lut_predelta, _perm_u32
from ..mem import _load_i32, _rsrc_of, raw_load


def _offset_i32(value):
    """An i32 SSA value or a 32-bit compile-time int as is; truncation and unit conversion come before."""
    if isinstance(value, (fx.Int32, fx.Uint32)):
        return value.ir_value()
    if (
        isinstance(value, ir.Value)
        and isinstance(value.type, ir.IntegerType)
        and value.type.width == 32
    ):
        return value
    if (
        isinstance(value, int)
        and not isinstance(value, bool)
        and -(1 << 31) <= value < (1 << 32)
    ):
        return fx.Uint32(value & 0xFFFFFFFF).ir_value()
    raise TypeError("offset: expected a precomputed 32-bit SSA value or 32-bit int")


class BufferTensor(fx.Tensor):
    """Buffer tensor whose load is one raw buffer load; keeps no extra dynamic Python fields."""

    @dsl_loc_tracing
    def __getitem__(self, coord):
        result = super().__getitem__(coord)
        return type(self)(result) if isinstance(result, fx.Tensor) else result

    def _packet_bits(self):
        if not is_target_address_space(
            self.address_space, TargetAddressSpace.BufferDesc
        ):
            raise TypeError("explicit buffer loads need a BufferDesc tensor")
        if (
            not self.layout.is_static
            or fx.rank(self.layout) != 1
            or self.stride.to_py_value() not in (1, (1,))
        ):
            raise ValueError(
                "explicit buffer loads take a static contiguous 1-D packet"
            )
        bits = fx.size(self).to_py_value() * self.dtype.width
        if bits not in (32, 64, 128):
            raise ValueError(
                "packets are 32/64/128 bits; issue 16 B + 8 B as two loads"
            )
        return bits

    @dsl_loc_tracing
    def load(self, *, voffset_bytes=None, soffset_bytes=0, aux=0):
        if voffset_bytes is None:
            if not isinstance(soffset_bytes, int) or soffset_bytes != 0 or aux != 0:
                raise ValueError("an explicit soffset / aux needs voffset_bytes too")
            return super().load()
        bits = self._packet_bits()
        if not isinstance(aux, int):
            raise TypeError("aux: expected a compile-time int")
        resource = fx.rocdl.get_buffer_rsrc(fx.get_iter(self))
        # Raw buffer load (see mem.raw_load).
        result = rocdl.RawPtrBufferLoadOp(
            ir.VectorType.get([bits // 32], fx.Uint32.ir_type),
            resource,
            _offset_i32(voffset_bytes),
            _offset_i32(soffset_bytes),
            aux=ir.IntegerAttr.get(fx.Int32.ir_type, aux),
        ).result
        return Vec(result).bitcast(self.dtype)


def packet_view(ptr, count, rows, row_bytes):
    """BufferTensor packets of ``count`` i32 over ``rows * row_bytes`` bytes from the
    fx.Pointer ``ptr``."""
    tensor = fx.rocdl.make_buffer_tensor(
        fx.make_view(ptr, fx.make_layout(1, 1)),
        max_size=False,
        num_records_bytes=rows * row_bytes,
    )
    return BufferTensor(fx.make_view(fx.get_iter(tensor), fx.make_layout(count, 1)))


def pack_bf16x2_rne(values):
    """Four FP32 -> two BF16x2 dwords, rounded to nearest even (pack_bf16x2 truncates normal values)."""
    bits = [fx.Float32(values[index]).bitcast(fx.Int32) for index in range(4)]
    rounded = [bit + (0x7FFF + (bit >> 16 & 1)) for bit in bits]
    return [
        rounded[pair * 2] >> 16 & 0xFFFF | rounded[pair * 2 + 1] & -65536
        for pair in range(2)
    ]


def set_priority(level):
    """s_setprio `level` for the waves of this workgroup."""
    # Raw: FlyDSL 0.5.3 has no stable s_setprio (not in fx.rocdl.__all__).
    fx.rocdl.s_setprio(level)


def _fp8_fragment(word):
    """MFMA operand fragment: the 8 FP8 values of an i64."""
    fragment = fx.make_rmem_tensor(fx.make_layout(8, 1), fx.Float8E4M3FNUZ)
    fragment.store(Vec.from_elements([word], fx.Int64).bitcast(fx.Float8E4M3FNUZ))
    return fragment


def mfma_fp8(target, a, b, accumulate):
    """target (4 x f32 registers) = a x b + (target if accumulate else 0) with one 16x16x32 FP8 MFMA; a and b are
    i64 words of 8 FP8 values."""
    if not accumulate:
        target.store(Vec.filled(4, 0.0, fx.Float32))
    atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, fx.Float8E4M3FNUZ))
    fx.gemm(atom, target, _fp8_fragment(a), _fp8_fragment(b), target)


# a8w4's fd2 W (weights.prepare_weights): a 16-row group's 128-K chunk is 1 KiB, lane q * 16 + r
# holding row r's 32-K group q, 8 nibbles per dword in K order. The scales of 32-row pair p and
# 256-K block b are dword p * (K / 4) + b * 64 + lane, byte (k_block % 2) * 2 + group % 2.
FD2_CHUNK_BYTES = 1024


def fd2_lane_offsets(wave, lane):
    """Byte voffsets (weights, scales) of the fd2 data replacing the 16 B fp8 unit a loader thread
    loads: row lane % 16 of 32-K group wave % 2 * 2 + lane // 32, half lane // 16 % 2.
    """
    unit_lane = (wave % 2 * 2 + lane // 32) * 16 + lane % 16
    return unit_lane * 16 + lane // 16 % 2 * 8, unit_lane * 4


def load_fd2(w_packet, scale_rsrc, voffsets, soffsets, k_block):
    """[w0, w1, scale dword, scale dword] of a packet in K block `k_block`; soffsets: the packet's
    wave-uniform (weights, scales) byte offsets. The 4th dword only keeps the stage 4 dwords.
    """
    w = Vec(
        w_packet.load(
            voffset_bytes=voffsets[0],
            soffset_bytes=k_block * FD2_CHUNK_BYTES + soffsets[0],
        )
    )
    s = fx.Int32(
        raw_load(T.i32, scale_rsrc, voffsets[1], (k_block >> 1) * 256 + soffsets[1])
    )
    return Vec.from_elements([fx.Int32(w[0]), fx.Int32(w[1]), s, s], fx.Int32)


def decode_fd2(value, selector):
    """load_fd2's [w0, w1, scale dword, -] -> 16 B of fp8 with the group scale folded in;
    `selector` replicates the index of the scale byte."""
    v = Vec(value)
    p = fx.Uint32(fx.Int32(v[2]))
    lut = _fp8_lut_predelta(_perm_u32(p, p, fx.Uint32(selector)))
    words = []
    for i in range_constexpr(2):
        pair = Vec(_fp4x8_to_fp8x8_fast(fx.Int32(v[i]), lut)).bitcast(fx.Int32)
        words += [fx.Int32(pair[0]), fx.Int32(pair[1])]
    return Vec.from_elements(words, fx.Int32)


def fd2_channel_factors(scale_ptr, *, rows, K, first_columns):
    """f32 2**(exp - 132) of columns c .. c + 3 for each c in first_columns; the int32 exponents
    of all `rows` weight rows follow their block scales."""
    exp_rsrc = _rsrc_of(scale_ptr + fx.Int64(rows * K // 128), rows * 4)
    return [
        [
            _channel_factor(_load_i32(exp_rsrc, (column + element) * 4))
            for element in range_constexpr(4)
        ]
        for column in first_columns
    ]
