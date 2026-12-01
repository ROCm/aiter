# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Buffer, load and conversion helpers of the gfx942 FP8 block-scale MoE kernels.

Names follow the gfx942 FP8 block-scale GEMM (gemm_a8w8_blockscale_8wave_gfx942.py). Offsets are bytes from the
descriptor base. A load prepares no address and inserts no wait: the caller owns alignment, the buffer range, the
wave-uniformity of soffset and the wait / barrier contract of the pipeline.
"""

import flydsl.expr as fx
from flydsl.expr import rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec


def _buffer_resource(ptr, num_records_bytes):
    """Buffer descriptor of num_records_bytes bytes from ptr: loads past them return zero, stores are dropped."""
    buffer = rocdl.make_buffer_tensor(
        fx.make_view(ptr, fx.make_layout(1, 1)),
        max_size=False,
        num_records_bytes=num_records_bytes,
    )
    return rocdl.get_buffer_rsrc(fx.get_iter(buffer))


def _buffer_load_dwordx4(rsrc, voffset_bytes, soffset_bytes, aux=0):
    """One buffer_load_dwordx4 ... offen of four i32 at byte voffset + soffset; aux: cache policy bits."""
    # Raw load, not fx.copy(BufferCopy128b): a copy atom addresses a layout coordinate, while these pipelines
    # issue a precomputed voffset (gathered rows; rows without a route point past the descriptor and read zero)
    # with the K-tile offset in soffset, as a single buffer_load_dwordx4.
    return Vec(
        rocdl.raw_ptr_buffer_load(
            T.i32x4,
            rsrc,
            fx.Int32(voffset_bytes).ir_value(),
            fx.Int32(soffset_bytes).ir_value(),
            aux,
        )
    )


def _buffer_load_dword(rsrc, voffset_bytes, soffset_bytes=0, dtype=fx.Int32):
    """One buffer_load_dword ... offen of an Int32 or Float32 at byte voffset + soffset."""
    # Raw load for the same reason as _buffer_load_dwordx4: one value per lane at a precomputed byte offset
    # (sorted IDs, scales, routing weights); lanes past the descriptor read zero.
    return dtype(
        rocdl.raw_ptr_buffer_load(
            dtype.ir_type,
            rsrc,
            fx.Int32(voffset_bytes).ir_value(),
            fx.Int32(soffset_bytes).ir_value(),
            0,
        )
    )


def pack_bf16x2_rne(values):
    """Four FP32 -> two BF16x2 dwords, rounded to nearest even."""
    bits = [fx.Float32(values[index]).bitcast(fx.Int32) for index in range(4)]
    rounded = [bit + (0x7FFF + (bit >> 16 & 1)) for bit in bits]
    return [
        rounded[pair * 2] >> 16 & 0xFFFF | rounded[pair * 2 + 1] & -65536
        for pair in range(2)
    ]
