# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Memory and conversion helpers of the gfx942 FP8 block-scale MoE kernels."""

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import rocdl
from flydsl._mlir.dialects.fly_rocdl import TargetAddressSpace
from flydsl.expr.meta import dsl_loc_tracing
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.typing import is_target_address_space

# The data carrier is separate from the access address: load() prepares no dynamic address and inserts no wait.
# An explicit buffer offset is the full byte offset from the descriptor base; it replaces, not adds to, the
# offset of a slice. The caller owns alignment, the buffer range, the wave-uniformity of soffset and the
# wait / barrier contract of the pipeline.


def _offset_i32(value):
    """Only takes an i32 SSA value that is already prepared; truncation and unit conversion come before the call."""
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
    raise TypeError(
        "an offset must be a precomputed 32-bit SSA value or a 32-bit compile-time integer"
    )


class BufferTensor(fx.Tensor):
    """One native buffer access per load of a buffer Tensor; keeps no extra dynamic Python state."""

    @dsl_loc_tracing
    def __getitem__(self, coord):
        result = super().__getitem__(coord)
        return type(self)(result) if isinstance(result, fx.Tensor) else result

    def _packet_bits(self):
        if not is_target_address_space(
            self.address_space, TargetAddressSpace.BufferDesc
        ):
            raise TypeError("an explicit buffer access needs a BufferDesc Tensor")
        if (
            not self.layout.is_static
            or fx.rank(self.layout) != 1
            or self.stride.to_py_value() not in (1, (1,))
        ):
            raise ValueError(
                "an explicit buffer access only takes a static contiguous 1-D packet"
            )
        bits = fx.size(self).to_py_value() * self.dtype.width
        if bits not in (32, 64, 128):
            raise ValueError(
                "packets are 32, 64 or 128 bits; 16 B + 8 B must be issued as two requests"
            )
        return bits

    @dsl_loc_tracing
    def load(self, *, voffset_bytes=None, soffset_bytes=0, aux=0):
        if voffset_bytes is None:
            if not isinstance(soffset_bytes, int) or soffset_bytes != 0 or aux != 0:
                raise ValueError(
                    "an explicit soffset / aux needs the full voffset_bytes as well"
                )
            return super().load()
        bits = self._packet_bits()
        if not isinstance(aux, int):
            raise TypeError("aux must be a compile-time integer")
        resource = fx.rocdl.get_buffer_rsrc(fx.get_iter(self))
        result = rocdl.RawPtrBufferLoadOp(
            ir.VectorType.get([bits // 32], fx.Uint32.ir_type),
            resource,
            _offset_i32(voffset_bytes),
            _offset_i32(soffset_bytes),
            aux=ir.IntegerAttr.get(fx.Int32.ir_type, aux),
        ).result
        return Vec(result).bitcast(self.dtype)


def pack_bf16x2_rne(values):
    """Four FP32 -> two BF16x2 dwords, rounded to nearest even."""
    bits = [fx.Float32(values[index]).bitcast(fx.Int32) for index in range(4)]
    rounded = [bit + (0x7FFF + (bit >> 16 & 1)) for bit in bits]
    return [
        rounded[pair * 2] >> 16 & 0xFFFF | rounded[pair * 2 + 1] & -65536
        for pair in range(2)
    ]
