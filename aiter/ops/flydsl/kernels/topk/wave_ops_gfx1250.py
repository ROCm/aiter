# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Wave, LDS, barrier and score-key helpers shared by the gfx1250 top-k kernels (wave32)."""

import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as llvm_dialect
from flydsl.expr import rocdl
from flydsl.expr.typing import T, as_ir_value

from ..communication_ops_utils import wave_uniform_i32
from ..dpp_utils import update_dpp_i32
from ..gfx1250_ops import other_half, row_xor

WAVE = 32
INF_BITS = 0x7F800000
NEG_INF_BITS = 0xFF800000


def signed(bits: int) -> int:
    """The int32 with these 32 bits."""
    return bits - (1 << 32) if bits >> 31 else bits


# Waves
# =====


def uniform(value):
    return wave_uniform_i32(value)


def ballot(cond):
    # FlyDSL has no typed ballot.
    return fx.Int32(rocdl.ballot(T.i32, as_ir_value(cond)))


def popcount(mask):
    return fx.Int32(fx.math.ctpop(mask))


def lowest_bit(mask):
    return fx.Int32(fx.math.cttz(mask))


def rank_in(mask, base):
    """*base* plus the number of lanes of *mask* below this lane."""
    # FlyDSL has no typed mbcnt.
    return fx.Int32(rocdl.mbcnt_lo(T.i32, as_ir_value(mask), as_ir_value(base)))


def readlane(value, lane):
    # FlyDSL has no typed readlane.
    lane = fx.Int32(lane)
    return fx.Int32(rocdl.readlane(T.i32, as_ir_value(value), as_ir_value(lane)))


def half_reduce(value, op):
    """*op* over the 16 lanes of this half of the wave, in every lane."""
    for mask in (1, 2, 4, 8):
        value = op(value, row_xor(value, mask))
    return value


def wave_reduce(value, op):
    """*op* over the 32 lanes, in every lane."""
    value = half_reduce(value, op)
    return op(value, other_half(value))


def _float_pick(name, a, b):
    # minnumf and maxnumf quiet both operands first, this is the bare instruction.
    a, b = as_ir_value(fx.Float32(a)), as_ir_value(fx.Float32(b))
    return fx.Float32(
        llvm_dialect.call_intrinsic(T.f32, f"llvm.{name}.f32", [a, b], [], [])
    )


def min_float(a, b):
    """The smaller float, or the other one if one is NaN."""
    return _float_pick("minimumnum", a, b)


def max_float(a, b):
    """The larger float, or the other one if one is NaN."""
    return _float_pick("maximumnum", a, b)


def _float_asm(text, *operands):
    op = llvm_dialect.InlineAsmOp(
        res=T.f32,
        operands_=[as_ir_value(fx.Float32(v)) for v in operands],
        asm_string=text,
        constraints="=v" + ",v" * len(operands),
        has_side_effects=False,
        is_align_stack=False,
    )
    return fx.Float32(op.res)


def half_reduce_float(value, name):
    """The "min" or "max" of a float over the 16 lanes of this half of the wave."""
    # LLVM quiets a moved float before it compares it, which takes 3 instructions a step.
    for mask in (1, 2, 4, 8):
        value = _float_asm(
            f"v_{name}_num_f32_dpp $0, $1, $1 row_xmask:{mask} row_mask:0xf "
            "bank_mask:0xf bound_ctrl:1",
            value,
        )
    return value


def wave_reduce_float(value, name):
    """The "min" or "max" of a float over the 32 lanes, in every lane."""
    value = half_reduce_float(value, name)
    other = other_half(value.bitcast(fx.Int32)).bitcast(fx.Float32)
    return _float_asm(f"v_{name}_num_f32_e32 $0, $1, $2", value, other)


def half_scan(value):
    """Sum over this lane and the lanes below it in this half of the wave."""
    for shift in (1, 2, 4, 8):
        row_shr = 0x110 | shift  # DPP control
        value = value + fx.Int32(update_dpp_i32(0, value, row_shr, 0xF, 0xF, True))
    return value


def wave_scan(value, lane):
    """Sum over this lane and the lanes below it."""
    value = half_scan(value)
    v, last = as_ir_value(value), as_ir_value(fx.Int32(-1))
    # FlyDSL has no typed permlanex16. Lane 15 of the other half has its sum.
    below = fx.Int32(rocdl.permlanex16(T.i32, v, v, last, last, False, False))
    return (lane >= 16).select(value + below, value)


def from_half(value, lane):
    """The i32 of lane *lane* (0..15) of this half of the wave."""
    v = as_ir_value(value)
    # FlyDSL has no typed permlane16 with a lane number per lane.
    return fx.Int32(
        rocdl.permlane16_var(T.i32, v, v, as_ir_value(fx.Int32(lane)), False, False)
    )


# Keys: integers in the order of the scores
# =========================================


def signed_key(bits):
    """Float bits as int32 with the order of the floats. Its own inverse."""
    return bits ^ ((bits >> 31) & 0x7FFFFFFF)


# Memory
# ======


def lds_ptr(addr, alignment=4):
    ptr = fx.PointerType.get(
        T.i32, address_space=fx.AddressSpace.Shared, alignment=alignment
    )
    return fx.inttoptr(ptr, fx.Int32(addr))


def lds_load(addr):
    return fx.generic_load(lds_ptr(addr), dtype=fx.Int32)


def lds_loads(addr, count):
    """*count* (2 or 4) neighbouring words from an address aligned to them."""
    v = fx.generic_load(lds_ptr(addr, 4 * count), dtype=fx.Int32, count=count)
    return [v[i] for i in range(count)]


def lds_store(addr, value):
    fx.generic_store(lds_ptr(addr), value)


def lds_store2(addr, low, high):
    """Store two neighbouring words at a multiple of 8 bytes."""
    words = fx.Vector.from_elements([low, high], fx.Int32)
    fx.generic_store(lds_ptr(addr, 8), words)


def lds_store4(addr, words):
    fx.generic_store(lds_ptr(addr, 16), fx.Vector.from_elements(words, fx.Int32))


def lds_fill4(addr, value: int):
    fx.generic_store(lds_ptr(addr, 16), fx.Vector.filled(4, value, fx.Int32))


def lds_add(addr, value):
    fx.atomic_add(lds_ptr(addr), value, syncscope=rocdl.SyncScope.WorkgroupOneAs)


def global_ptr(addr, dtype, alignment):
    ptr = fx.PointerType.get(
        dtype, address_space=fx.AddressSpace.Global, alignment=alignment
    )
    return fx.inttoptr(ptr, addr)


def global_store(addr, words, alignment=4):
    data = words[0] if len(words) == 1 else fx.Vector.from_elements(words, fx.Int32)
    fx.generic_store(global_ptr(addr, T.i32, alignment), data)


def row_buffer(addr, num_bytes):
    """A load behind the end of this buffer returns 0 and costs no traffic."""
    ptr = global_ptr(addr, T.f32, 16)
    return rocdl.get_buffer_rsrc(
        rocdl.make_buffer_ptr(ptr, num_records_bytes=fx.Int64(num_bytes))
    )


def buffer_load4(buffer, offset, uniform_offset=0):
    """4 scores from *offset* + *uniform_offset* bytes on."""
    ty = fx.Vector.make_type(4, fx.Float32)
    # A typed load of a buffer pointer has no bounds of its own for each lane.
    vec = rocdl.raw_ptr_buffer_load(
        ty, buffer, fx.Int32(offset), fx.Int32(uniform_offset), aux=0
    )
    return fx.Vector(vec, (4,), fx.Float32)


def byte_addr(addr, index, scale=1):
    """64-bit address *index* * *scale* bytes behind *addr*."""
    return addr + fx.Int64(index) * fx.Int64(scale)


# Order
# =====


def fence():
    """Keep the compiler from moving memory accesses across."""
    fx.memory_fence(
        syncscope=fx.SyncScope.SingleThread, ordering=fx.AtomicOrdering.AcqRel
    )


# gpu.barrier would also wait for the global loads in flight, so these are raw.
def barrier_signal():
    """Arrive at the barrier once all LDS stores of this wave are done."""
    fence()
    rocdl.s_wait_dscnt(0)
    rocdl.s_barrier_signal(-1)
    fence()


def barrier_wait():
    fence()
    rocdl.s_barrier_wait(-1)
    fence()


def barrier():
    barrier_signal()
    barrier_wait()


# Hints for the compiler
# ======================


def hidden(value, reg="v"):
    """*value*, where the compiler can neither see through nor hoist."""
    # Side effects keep it in place, which pin_i32 and opaque_sgpr_i32 do not do.
    op = llvm_dialect.InlineAsmOp(
        res=T.i32,
        operands_=[as_ir_value(fx.Int32(value))],
        asm_string="",
        constraints=f"={reg},0",
        has_side_effects=True,
        is_align_stack=False,
    )
    return fx.Int32(op.res)


def no_word():
    """An int32 that nothing reads, so it takes no register."""
    # FlyDSL has no typed poison.
    return fx.Int32(llvm_dialect.mlir_poison(T.i32))


def no_scores():
    """A vector of 4 scores that nothing reads, so it takes no registers."""
    # FlyDSL has no typed poison.
    ty = fx.Vector.make_type(4, fx.Float32)
    return fx.Vector(llvm_dialect.mlir_poison(ty), (4,), fx.Float32)


def end_lanes():
    """Close a branch over lanes that ends the uniform branch around it.

    LLVM would merge the two ends, and what the outer branch chooses would then count as
    different per lane.
    """
    rocdl.sched_barrier(0)
