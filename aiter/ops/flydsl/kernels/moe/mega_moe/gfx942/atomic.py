# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Atomics between workgroups and the coherent loads / stores that poll and publish what
they guard: global ones monotonic at agent scope (across the XCD L2s) or system scope
(another rank's memory), LDS ones at workgroup scope; "one-as" orders one address space.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr
from flydsl.expr.typing import T

from ....communication_ops_utils import _device_trap, hw_xcc_id, load_i32_global_agent
from ....communication_ops_utils import atomic_add_global_at as _atomic_add_at
from ....communication_ops_utils import load_i32_global_system as _sys_load_at
from ....communication_ops_utils import (  # noqa: F401  (re-exported to the kernels)
    store_i32_global_system_monotonic as _sys_store_at,
)
from .hw import _sleep

# spin_ge's polling load by scope
_POLL = {"agent-one-as": load_i32_global_agent, "one-as": _sys_load_at}
# Debug, off (0) in every build: N > 0 makes every spin on another workgroup or rank
# (spin_ge, comm._flag_wait, small_M's flag wait) trap (s_trap 2) after N polls, as
# spin_until_ge_i64's max_iters does, so a call whose peer never launched (one rank
# raised on the host) aborts instead of hanging. Set it here, before the kernels
# compile: the kernels it builds differ in IR, so FlyDSL caches them apart.
SPIN_TIMEOUT_ITERS = 0


def _latomic_add(lds, idx, val):
    """old = lds[idx] += val (i32 LDS pointer), workgroup scope."""
    return fx.atomic_add(lds + idx, fx.Int32(val), syncscope="workgroup")


def _inv_l1():
    """Invalidate the CU's L1 (to read data written through before an awaited flag)."""
    # Raw asm: FlyDSL 0.5.3 has no stable L1-only invalidate. fx.memory_fence(Acquire)
    # emits buffer_inv sc1 at agent scope (the L2 too) and nothing at workgroup scope
    # (gfx942 compile-only probe).
    llvm.inline_asm(None, [], "buffer_inv sc0", "", has_side_effects=True)


@flyc.jit
def spin_ge(addr, target, scope):
    """Poll the i32 at ``addr`` (monotonic at ``scope``) until it is >= ``target``, then
    invalidate the L1 only: local memory, mapped MTYPE_RW (amdgpu.mtype_local=0, the
    default), keeps its L2 lines coherent by probes, where a scoped acquire would also
    walk the L2 for non-local (MTYPE NC) lines. SPIN_TIMEOUT_ITERS > 0: trap after that
    many polls."""
    seen = _POLL[scope](addr)
    if const_expr(SPIN_TIMEOUT_ITERS > 0):
        polls = fx.Int32(0)
        while seen < target:
            polls = polls + fx.Int32(1)
            if polls >= fx.Int32(SPIN_TIMEOUT_ITERS):
                _device_trap()
            _sleep(2)
            seen = _POLL[scope](addr)
    else:
        while seen < target:
            _sleep(2)
            seen = _POLL[scope](addr)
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


def _home_queue(xcds):
    """The one of the 8 per-XCD task queues this workgroup serves first: its XCD's on 8
    XCDs; on 4 (MI308X, round-robin dispatch: workgroup b on XCD b % 4) every other
    dispatch round takes the XCD's second queue, so every queue has workgroups."""
    assert xcds in (4, 8), xcds
    xcc = hw_xcc_id() & fx.Int32(7)
    if xcds == 8:
        return xcc
    rounds = fx.Int32(fx.block_idx.x) // fx.Int32(xcds)
    return xcc + fx.Int32(xcds) * (rounds % fx.Int32(8 // xcds))
