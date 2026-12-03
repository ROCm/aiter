# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Atomics between workgroups and the coherent loads / stores that poll and publish what
they guard: global ones monotonic at agent scope (across the XCD L2s) or system scope
(another rank's memory), LDS ones at workgroup scope; "one-as" orders one address space.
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
        fx.Int64(lds_i32 + idx * 4),
    )
    return fx.atomic_add(ptr, fx.Int32(val), syncscope="workgroup")


def _atomic_add_at(addr, value, scope):
    """Monotonic i32 fetch-add at an i64 address (scope "agent-one-as" or "one-as")."""
    return fx.atomic_add(_ptr_i32(addr), fx.Int32(value), syncscope=scope)


def _atomic_load_at(addr, scope):
    """Monotonic i32 load at an i64 address, coherent at ``scope`` (polling)."""
    return fx.generic_load(
        _ptr_i32(addr), memory_order=fx.AtomicOrdering.Monotonic, syncscope=scope
    )


def _sys_store_at(addr, value):
    """System-scope relaxed atomic i32 store (sc0 sc1: written through)."""
    fx.generic_store(
        _ptr_i32(addr), fx.Int32(value), memory_order=fx.AtomicOrdering.Monotonic
    )


def _sys_load_at(addr):
    """System-scope relaxed atomic load (sc0 sc1) of an i32 at an i64 address."""
    return fx.generic_load(_ptr_i32(addr), memory_order=fx.AtomicOrdering.Monotonic)


def _inv_l1():
    """Invalidate the CU's L1 (to read data written through before an awaited flag)."""
    # Raw asm: FlyDSL 0.5.3 has no stable L1-only invalidate. fx.memory_fence(Acquire)
    # emits buffer_inv sc1 at agent scope (the L2 too) and nothing at workgroup scope
    # (gfx942 compile-only probe).
    llvm.inline_asm(None, [], "buffer_inv sc0", "", has_side_effects=True)


@flyc.jit
def spin_ge(addr, target, scope):
    """Poll the i32 at ``addr`` (monotonic at ``scope``) until it is >= ``target``, then
    invalidate the L1 only: local memory lines are kept coherent by probes, where a
    scoped acquire would also walk the L2 for non-local (MTYPE NC) lines."""
    seen = _atomic_load_at(addr, scope)
    while seen < target:
        _sleep(2)
        seen = _atomic_load_at(addr, scope)
    _inv_l1()


@flyc.jit
def lane0_add(lane, addr, value):
    """Atomic add (agent scope) by lane 0 only: its old value in lane 0, 0 elsewhere.
    The address goes through an opaque VGPR zero: at a uniform address LLVM's atomic
    optimizer would sum the lanes in a 64-step loop and broadcast the result."""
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
    """The one of the 8 per-XCD task queues this workgroup serves first: its XCD's on 8
    XCDs; on 4 (MI308X, round-robin dispatch: workgroup b on XCD b % 4) every other
    dispatch round takes the XCD's second queue, so every queue has workgroups."""
    assert xcds in (4, 8), xcds
    xcc = _xcc_id()
    if xcds == 8:
        return xcc
    rounds = fx.Int32(fx.block_idx.x) // fx.Int32(xcds)
    return xcc + fx.Int32(xcds) * (rounds % fx.Int32(8 // xcds))
