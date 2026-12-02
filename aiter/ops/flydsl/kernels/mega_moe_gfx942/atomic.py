# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Atomics between workgroups, and the coherent loads and stores that poll and publish
what they guard.

Global atomics are monotonic at agent scope (coherent across the XCD L2s) or at system
scope for another rank's memory, LDS atomics at workgroup scope. The "one-as" scopes
order the accessed address space only.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr.typing import T

from .hw import _sleep
from .mem import _pointer


def _ptr_i32(addr):
    """i32 global pointer at the i64 device address ``addr``."""
    return _pointer(addr, fx.Int32, 4)


def _latomic_add(lds_i32, idx, val):
    """old = LDS i32 [idx] += val, workgroup scope."""
    ptr = fx.inttoptr(
        fx.PointerType.get(T.i32, fx.AddressSpace.Shared, 4),
        fx.Int64(lds_i32 + idx * fx.Int32(4)),
    )
    return fx.atomic_add(ptr, fx.Int32(val), syncscope="workgroup")


def _atomic_add_at(addr, value, scope):
    """Monotonic i32 fetch-add at an i64 address ("agent-one-as": device, "one-as":
    system, e.g. another rank's memory)."""
    return fx.atomic_add(_ptr_i32(addr), fx.Int32(value), syncscope=scope)


def _atomic_load_at(addr, scope):
    """Monotonic i32 load at an i64 address, coherent at ``scope`` (polling)."""
    return fx.generic_load(
        _ptr_i32(addr), memory_order=fx.AtomicOrdering.Monotonic, syncscope=scope
    )


def _sys_store_at(addr, value):
    """System-scope relaxed atomic store (sc0 sc1: written through) of an i32 at an i64
    address."""
    fx.generic_store(
        _ptr_i32(addr), fx.Int32(value), memory_order=fx.AtomicOrdering.Monotonic
    )


def _sys_load_at(addr):
    """System-scope relaxed atomic load (sc0 sc1) of an i32 at an i64 address."""
    return fx.generic_load(_ptr_i32(addr), memory_order=fx.AtomicOrdering.Monotonic)


def _inv_l1():
    """Invalidate the CU's L1 (data written through, or into the uncached MORI heap,
    before the flag a wave waited for)."""
    # Raw asm: FlyDSL 0.5.3 has no stable L1-only invalidate. fx.memory_fence(Acquire)
    # emits buffer_inv sc1 at agent scope (the L2 too) and nothing at workgroup scope
    # (gfx942 compile-only probe).
    llvm.inline_asm(None, [], "buffer_inv sc0", "", has_side_effects=True)


@flyc.jit
def spin_ge(addr, target, scope):
    """Poll the i32 at ``addr`` (monotonic at ``scope``) until it is >= ``target``, then
    invalidate the L1. On gfx942 a scoped acquire also walks the L2 for non-local (MTYPE
    NC) lines; local memory lines are kept coherent by probes, so data in local memory
    written through (or back) before the flag needs only the L1 invalidated."""
    seen = _atomic_load_at(addr, scope)
    while seen < target:
        _sleep(2)
        seen = _atomic_load_at(addr, scope)
    _inv_l1()


@flyc.jit
def lane0_add(lane, addr, value):
    """Atomic add of ``value`` at the i64 ``addr`` by lane 0 only (agent scope; its old
    value in lane 0, 0 elsewhere). The address goes through an opaque VGPR zero: at a
    uniform address LLVM's atomic optimizer would sum the lanes in a 64-step loop (and
    read the result back at once to broadcast it)."""
    taken = fx.Int32(0)
    if lane == 0:
        # Raw asm: FlyDSL 0.5.3 has no stable opaque value. Without it the atomic gains
        # an mbcnt / bcnt / readfirstlane lane reduction (+10 of 24 instructions in a
        # gfx942 compile-only probe).
        zero = fx.Int32(
            llvm.inline_asm(T.i32, [], "v_mov_b32 $0, 0", "=v", has_side_effects=True)
        )
        taken = _atomic_add_at(fx.Int64(addr) + fx.Int64(zero), value, "agent-one-as")
    return taken


def _xcc_id():
    """The XCD this wave runs on: 0..7 on MI300X, 0..3 on MI308X."""
    # Raw asm: FlyDSL 0.5.3 has no stable hardware-register read (s_getreg).
    return fx.Int32(
        llvm.inline_asm(
            T.i32,
            [],
            "s_getreg_b32 $0, hwreg(HW_REG_XCC_ID)",
            "=s",
            has_side_effects=True,
        )
    ) & fx.Int32(7)


def _home_queue(xcds):
    """The one of the kernels' 8 per-XCD task queues this workgroup serves first, on
    a GPU of ``xcds`` XCDs: its XCD's on 8 (MI300X). On 4 (MI308X) each XCD serves two
    queues: workgroup b runs on XCD b % 4 (round-robin dispatch), and every other
    round of that dispatch starts on the XCD's second queue, so every queue has
    workgroups of its own."""
    assert xcds in (4, 8), xcds
    xcc = _xcc_id()
    if xcds == 8:
        return xcc
    rounds = fx.Int32(fx.block_idx.x) // fx.Int32(xcds)
    return xcc + fx.Int32(xcds) * (rounds % fx.Int32(8 // xcds))
