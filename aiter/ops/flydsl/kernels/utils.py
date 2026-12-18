# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2025-2026 FlyDSL Project Contributors

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, rocdl
from flydsl.expr.typing import T


def rcp_f32(value):
    """``v_rcp_f32`` through the raw ROCDL op, which is not stable FlyDSL API:
    no stable expression lowers to it alone (see ``afn_rcp_f32``)."""
    return rocdl.rcp(T.f32, value)


def afn_rcp_f32(value):
    """Approximate reciprocal expressed as afn division.

    This also lowers to ``v_rcp_f32``, but retains the surrounding fast-math
    flags used by schedule-sensitive attention kernels.
    """
    with fx.arith.fastmath("afn"):
        return fx.Float32(1.0) / fx.Float32(value)


def pin_vector(value):
    """Materialize ``value`` here through tied asm.

    FlyDSL has no optimization-barrier expression. This prevents LLVM
    from sinking schedule-sensitive softmax work across a barrier.
    """
    value = fx.Vector(value)
    words = value.bitcast(fx.Int32) if value.dtype.width < 32 else value
    tied = fx.Vector(
        llvm.inline_asm(
            words.ir_value().type,
            [words.ir_value()],
            "",
            "=v,0",
            has_side_effects=True,
        )
    )
    return tied.bitcast(value.dtype) if value.dtype.width < 32 else tied


def uniform_i32(value):
    """Move lane 0's i32 to an SGPR with the raw ``readfirstlane`` ROCDL op,
    which is not stable FlyDSL API: none broadcasts a lane to an SGPR."""
    return fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(value)))


def uniform_i64(value):
    """Move both halves of an i64 to SGPRs."""
    value = fx.Int64(value)
    lo = uniform_i32(fx.Int32(value & fx.Int64(0xFFFFFFFF)))
    hi = uniform_i32(fx.Int32(value >> 32))
    return (fx.Int64(hi) << 32) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF))


def permlane16_swap_i32(x, y):
    """Swap 16-lane halves between two i32 values with ``v_permlane16_swap``.

    FlyDSL has no stable cross-lane swap, so this builds the raw ROCDL op and
    unpacks its two-value LLVM struct."""
    swapped = rocdl.permlane16_swap(
        ir.Type.parse("!llvm.struct<(i32, i32)>"),
        x.ir_value(),
        y.ir_value(),
        False,
        False,
    )
    return fx.Int32(llvm.extractvalue(T.i32, swapped, [0])), fx.Int32(
        llvm.extractvalue(T.i32, swapped, [1])
    )


def lds_dma_16b(rsrc, lds_ptr, voffset, aux=0):
    """Buffer-load 16 bytes a lane from ``voffset`` of ``rsrc`` straight to LDS.

    cdna4.BufferLoadAsyncLDS fixes the cache policy at 0, takes a tensor view
    that rebuilds the V# a caller hoists, and tracks completion by asyncmark
    rather than vmcnt, so this is the raw ROCDL op; ``aux`` is its cache
    policy (2: non-temporal)."""
    fx.rocdl.raw_ptr_buffer_load_async_lds(
        rsrc,
        lds_ptr,
        fx.Int32(16).ir_value(),
        fx.Int32(voffset).ir_value(),
        fx.Int32(0).ir_value(),
        fx.Int32(0).ir_value(),
        aux=ir.IntegerAttr.get(ir.IntegerType.get_signless(32), aux),
    )


def any_lane(pred):
    """Whether ``pred`` holds in any lane, with one SALU ballot: FlyDSL has no
    stable ballot, and a warp_reduce OR is six cross-lane shuffles."""
    return fx.Int64(rocdl.ballot(T.i64, pred.ir_value())) != fx.Int64(0)


def set_priority(level: int):
    """``s_setprio``: FlyDSL has no stable wave-priority op."""
    rocdl.s_setprio(level)


def sched_barrier():
    """A full scheduling barrier: FlyDSL has no stable ``sched_barrier``."""
    rocdl.sched_barrier(0)


def no_packed_fp32_attrs():
    """Kernel ``value_attrs`` that disable packed FP32 VALU ops. FlyDSL has no
    LLVM target-features compile hint, so the kernel attribute sets it."""
    return {
        "llvm.target_features": ir.Attribute.parse(
            '#llvm.target_features<["-packed-fp32-ops"]>'
        )
    }


def opaque_i32(value):
    """Hide a known i32 constant from LLVM without imposing a schedule barrier.

    FlyDSL has no opaque-value expression, so this uses side-effect-free tied
    asm."""
    return fx.Int32(
        llvm.inline_asm(
            T.i32,
            [fx.Int32(value).ir_value()],
            "",
            "=v,0",
            has_side_effects=False,
        )
    )


def pow2_shift(value: int) -> int:
    assert value > 0 and (value & (value - 1)) == 0
    return value.bit_length() - 1


def is_pow2(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def udiv_pow2(value, divisor: int):
    return value >> fx.Int32(pow2_shift(divisor))


def urem_pow2(value, divisor: int):
    return value & fx.Int32(divisor - 1)


def udiv_const(value, divisor: int):
    if const_expr(is_pow2(divisor)):
        return udiv_pow2(value, divisor)
    return value // fx.Int32(divisor)


def urem_const(value, divisor: int):
    if const_expr(is_pow2(divisor)):
        return urem_pow2(value, divisor)
    return value % fx.Int32(divisor)
