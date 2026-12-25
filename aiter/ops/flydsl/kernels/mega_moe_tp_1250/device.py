# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Inline MX placement and scoped publication for the persistent TP grid."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.utility.mx_types import MxDtypeInt
from flydsl._mlir.dialects import llvm
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ..quant_utils import (
    emit_cvt_scalef32_pk8_fp4_bf16,
    emit_cvt_scalef32_pk8_fp8_f32,
    emit_mx_e8m0_scale,
)
from . import schedule as s

AGENT = rocdl.SyncScope.Agent
SYSTEM = rocdl.SyncScope.OneAs
MONO = fx.AtomicOrdering.Monotonic


def wide(ptr):
    """The epoch and peer tags are naturally aligned pairs of dwords."""
    ty = fx.PointerType.get(fx.Int64.ir_type, fx.AddressSpace.Global, 8)
    return fx.inttoptr(ty, fx.Int64(fx.ptrtoint(ptr)))


def uniform(value):
    # The wave index and tile metadata are SGPR operands of the TDM descriptors.
    return fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(value).ir_value()))


def counter(ptr):
    return fx.Int32(
        fx.generic_load(ptr, memory_order=MONO, syncscope=AGENT, volatile=True)
    )


def reset(ptr):
    fx.generic_store(ptr, fx.Int32(0), memory_order=MONO, syncscope=AGENT)


def publish(ptr):
    return fx.Int32(
        fx.atomic_add(
            ptr, fx.Int32(1), ordering=fx.AtomicOrdering.Release, syncscope=AGENT
        )
    )


def clock():
    # FlyDSL 0.6 has no typed steady counter; the gfx1250 counter runs at 100 MHz.
    return fx.Int64(llvm.call_intrinsic(T.i64, "llvm.readsteadycounter", [], [], []))


@flyc.jit
def wait_ready(ptr, target, error, bit=1):
    value = counter(ptr)
    if value < target:
        # Do not serialize already-ready consumers on the device clock.
        start = clock()
        count = fx.Int32(0)
        alive = fx.Boolean(True)
        while (value < target) & alive:
            rocdl.s_sleep(1)
            value = counter(ptr)
            count = count + fx.Int32(1)
            if (count & fx.Int32(1023)) == 0:
                alive = (clock() - start) < fx.Int64(2_000_000_000)
        if value < target:
            fx.atomic_or(error, fx.Int32(bit), syncscope=AGENT)
    fx.memory_fence(ordering=fx.AtomicOrdering.Acquire, syncscope=AGENT)


def read_block(x, token, block):
    base = x + token * (s.HIDDEN // 2) + block * 16
    return [fx.generic_load(base + k * 4, count=4) for k in range_constexpr(4)]


def quant_block(words, shared):
    """One lane owns a complete 32-value MX block (four BF16x8 loads)."""
    vals = []
    for part in words:
        for i in range_constexpr(4):
            pair = fx.Int32(part[i])
            vals.append((pair << 16).bitcast(fx.Float32))
            vals.append((pair & fx.Int32(-65536)).bitcast(fx.Float32))
    level = [abs(v) for v in vals]
    while len(level) > 1:
        reduced = []
        for i in range(0, len(level), 3):
            v = level[i]
            for other in level[i + 1 : i + 3]:
                v = fx.maxnumf(v, other)
            reduced.append(v)
        level = reduced
    dtype = MxDtypeInt.FP8_E4M3 if shared else MxDtypeInt.FP4_E2M1
    maximum = fx.minnumf(level[0], fx.Float32(3.4028234663852886e38))
    exponent = fx.max(fx.Int32(emit_mx_e8m0_scale(maximum, dtype=dtype)), fx.Int32(1))
    scale = (exponent << 23).bitcast(fx.Float32)
    packed = []
    for i in range_constexpr(4):
        if shared:
            x = Vec.from_elements(vals[8 * i : 8 * i + 8], fx.Float32)
            q = Vec(
                emit_cvt_scalef32_pk8_fp8_f32(
                    x.ir_value(),
                    scale.ir_value(),
                    v2i32_ty=T.vec(2, T.i32),
                    rocdl=rocdl,
                )
            )
            packed.extend([fx.Int32(q[0]), fx.Int32(q[1])])
        else:
            x = Vec(words[i]).bitcast(fx.BFloat16)
            packed.append(
                fx.Int32(
                    emit_cvt_scalef32_pk8_fp4_bf16(
                        x.ir_value(), scale.ir_value(), i32_ty=T.i32
                    )
                )
            )
    return packed, fx.Int8(exponent)


def place(payload, scales, row, block, packed, exponent):
    off = row * (s.HIDDEN // 32) + block
    for part in range_constexpr(len(packed) // 4):
        v = Vec.from_elements(packed[part * 4 : part * 4 + 4], fx.Int32)
        fx.generic_store(payload + off * len(packed) + part * 4, v)
    fx.generic_store(fx.recast_iter(fx.Int8, scales) + off, exponent)
