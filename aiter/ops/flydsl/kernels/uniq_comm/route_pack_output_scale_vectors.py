# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Frozen helpers for the retained receive route+pack configuration.

Only the fixed public route_pack factory selects these helpers.
Function bodies retain the validated constexpr branches, memory
completion waits and publication protocol.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr

from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_store as store,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    ptr_buf_tensor as view,
)


@flyc.jit
def store_wave_scales(
    output: fx.Pointer,
    staging: fx.Pointer,
    destination: fx.Int32,
    rows: fx.Constexpr[int],
    hidden: fx.Constexpr[int],
    threads: fx.Constexpr[int],
    pad: fx.Constexpr[int],
    output_cpol: fx.Constexpr[int],
    zero: fx.Constexpr[bool],
    thread_offset: fx.Int32 = 0,
):
    tid = fx.Uint32(fx.thread_idx.x - thread_offset)
    # FlyDSL 0.5 has no typed readfirstlane. Every supported ScaleA stripe
    # ends on a wave32 boundary; this condition changes SCC, not EXEC.
    # ISA548 shows masked ScaleA tails drain XACK on EXEC restoration.
    wave = fx.Int32(fx.rocdl.readfirstlane(fx.Int32.ir_type, tid // 32))
    sw, sp, units = hidden // 128, hidden // 128 + pad, rows * (hidden // 128) // 4
    os = view(output, fx.Int32, unit_elems=4, unit_stride=1)
    for part in range_constexpr((units + threads - 1) // threads):
        valid_waves = min(threads, units - part * threads) // 32
        if wave < valid_waves:
            unit = part * threads + tid
            row, column = unit % (rows // 4) * 4, unit // (rows // 4)
            values = []
            for word in range_constexpr(4):
                value = fx.Int32(0x7F7F7F7F)
                if const_expr(not zero):
                    value = fx.Int32(staging[(row + word) * sp + column])
                values.append(value)
            offset = (
                (fx.Uint32(destination) // 128 * sw + column) * 128
                + fx.Uint32(destination) % 128
                + row
            )
            store(
                os,
                offset,
                fx.Vector.from_elements(values, fx.Int32),
                fx.Int32,
                4,
                cache_modifier=output_cpol,
            )
