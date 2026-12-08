# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Final two-input BF16 reduction with one rounding on gfx1250."""

import flydsl.expr as fx
from flydsl._mlir.dialects import llvm

from .combine_routed import _mix_add_bf16


def ordered_add(acc, values, mixed):
    # Multiplication by exactly 1.0 preserves each routed slot's ordered FP32 sum.
    return (
        _mix_add_bf16(acc, values.bitcast(fx.Int32))
        if mixed
        else acc + values.to(fx.Float32)
    )


def packed_add_bf16(first, second):
    # FlyDSL 0.5 has no typed packed BF16 add atom. CDNA5 ISA 7.7 p83
    # specifies RNE and preserved denorms; 15.10 p437 defines both halves.
    # This is used only for a final two-input sum, never an intermediate sum
    # with further contributions. Checks over all 65536 single-input patterns
    # and 4784128 addition pairs agree with ordered FP32 addition followed by
    # the final BF16 conversion for non-NaNs; NaNs are checked as NaNs. The
    # complete two-input Cartesian product has not been exhaustively checked.
    packed_first = first.bitcast(fx.Int32)
    packed_second = second.bitcast(fx.Int32)
    values = []
    for index in range(4):
        value = llvm.inline_asm(
            fx.Int32.ir_type,
            [packed_first[index].ir_value(), packed_second[index].ir_value()],
            "v_pk_add_bf16 $0, $1, $2",
            "=v,v,v",
            has_side_effects=False,
        )
        values.append(fx.Int32(value))
    return fx.Vector.from_elements(values, fx.Int32).bitcast(fx.BFloat16)


def single_add_bf16(values):
    # Positive zero keeps the ordered reduction's signed-zero policy.
    return packed_add_bf16(values, fx.Vector.filled(8, 0.0, fx.BFloat16))
